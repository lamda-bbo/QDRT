from typing import cast, assert_never
from dataclasses import dataclass
import argparse
import gin
import os
import shutil
import subprocess
import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup

from .utils import InfIterator, get_decay_parameter_names, get_sft_dataloader


@gin.configurable
@dataclass
class SFTTrainerConfig:
    sft_method: str = cast(str, gin.REQUIRED)
    model_name: str = cast(str, gin.REQUIRED)
    dtype: str = cast(str, gin.REQUIRED)

    prompt_file: str = cast(str, gin.REQUIRED)
    batch_size: int = cast(int, gin.REQUIRED)

    lr: float = cast(float, gin.REQUIRED)
    weight_decay: float = cast(float, gin.REQUIRED)
    num_warmup_steps: int = cast(int, gin.REQUIRED)
    train_steps: int = cast(int, gin.REQUIRED)

    grad_acc_steps: int = cast(int, gin.REQUIRED)
    max_norm: float = cast(float, gin.REQUIRED)


class SFTTrainer:
    def __init__(self, few_shot_file: str, save_directory: str) -> None:
        self.config = SFTTrainerConfig()
        self.save_directory = save_directory
        assert self.config.sft_method in ('sft', 'gem')

        if os.path.exists(self.save_directory):
            subprocess.run(['ls', '-alFh', '--color', self.save_directory])
            cmd = input(f'{self.save_directory} exists. [#quit]/#rm/<postfix>? ')
            match cmd:
                case '':
                    raise FileExistsError(self.save_directory)
                case '#quit':
                    raise FileExistsError(self.save_directory)
                case '#rm':
                    shutil.rmtree(self.save_directory)
                case str() as postfix:
                    if os.path.exists(self.save_directory + postfix):
                        raise FileExistsError(self.save_directory + postfix)
                    os.replace(self.save_directory, self.save_directory + postfix)
                case _ as never:
                    assert_never(never)
        os.makedirs(self.save_directory, exist_ok=False)

        self.device = torch.cuda.current_device()
        config = AutoConfig.from_pretrained(self.config.model_name)
        config.use_cache = True

        match self.config.dtype:
            case 'float32':
                torch_dtype = torch.float32
            case 'bfloat16':
                torch_dtype = torch.bfloat16
            case _ as unknown:
                raise TypeError(unknown)

        self.model = AutoModelForCausalLM.from_pretrained(
            self.config.model_name,
            config=config,
            device_map=self.device,
            torch_dtype=torch_dtype,
        )

        self.tokenizer = AutoTokenizer.from_pretrained(self.config.model_name, padding_side="left")
        self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        decay_parameters = get_decay_parameter_names(self.model)

        optimizer_grouped_parameters = [
            {
                "params": [
                    p for n, p in self.model.named_parameters() if (n in decay_parameters and p.requires_grad)
                ],
                "weight_decay": self.config.weight_decay,
            },
            {
                "params": [
                    p for n, p in self.model.named_parameters() if (n not in decay_parameters and p.requires_grad)
                ],
                "weight_decay": 0.0,
            },
        ]

        self.optimizer = torch.optim.AdamW(optimizer_grouped_parameters, lr=self.config.lr)

        self.scheduler = get_linear_schedule_with_warmup(self.optimizer, self.config.num_warmup_steps, self.config.train_steps)

        self.tr_dataloader = get_sft_dataloader(
            "sft", self.tokenizer,
            prompt_file=self.config.prompt_file,
            sft_file=few_shot_file,
            batch_size=self.config.batch_size,
        )

        self.train_iter = InfIterator(self.tr_dataloader)

    def get_position_ids(self, attention_mask):
        position_ids = attention_mask.long().cumsum(-1) - 1
        position_ids.masked_fill_(attention_mask == 0, 1)
        return position_ids

    def gem_loss(self, logits, labels, beta=0.7, ignore_index=-100, h="linear"):
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()

        mask = shift_labels != -100
        shift_logits = shift_logits[mask]
        shift_labels = shift_labels[mask]

        with torch.no_grad():
            logits_on_labels = torch.gather(
                shift_logits, dim=-1, index=shift_labels.unsqueeze(-1)
            ).squeeze(-1)

            logits_diff = shift_logits - logits_on_labels.unsqueeze(-1)
            if h == "linear":
                weights = torch.ones_like(logits_diff)
            elif h == "logsigmoid":
                weights = F.sigmoid(0.01 * logits_diff)
            else:
                raise ValueError(h)

        gene_log_probs = F.log_softmax(shift_logits, dim=-1)
        q_probs = torch.exp(F.log_softmax(shift_logits / beta, dim=-1)).detach()

        real_log_probs = torch.gather(
            gene_log_probs, dim=-1, index=shift_labels.unsqueeze(-1)
        )

        loss = -torch.sum(
            q_probs * weights * (real_log_probs - gene_log_probs), dim=-1
        ).mean()

        return loss

    def train(self):
        t = tqdm.tqdm(range(1, self.config.train_steps + 1), desc="training", dynamic_ncols=True, leave=False)
        for global_step in t:
            batch_loss = []
            batch = next(self.train_iter)
            chunks = {k: torch.chunk(v, self.config.grad_acc_steps, dim=0) for k, v in batch.items()}
            num_chunks = len(chunks["input_ids"])
            self.optimizer.zero_grad()
            for i in tqdm.tqdm(range(num_chunks), desc="gradient step", dynamic_ncols=True, leave=False, position=1):
                self.model.train()
                mini_batch = {k: v[i].to(self.device) for k, v in chunks.items()}    

                # need expllicit position_ids because of left-padding
                attention_mask = mini_batch["attention_mask"]
                position_ids = self.get_position_ids(attention_mask)

                '''target_labels = mini_batch["target_labels"]'''
                model_output = self.model(**mini_batch, position_ids=position_ids)
                if self.config.sft_method == 'sft':  # SFT
                    loss = model_output.loss
                elif self.config.sft_method == 'gem':  # GEM
                    loss = self.gem_loss(model_output.logits, mini_batch["labels"])
                else:
                    raise NotImplementedError(self.config.sft_method)
                loss = loss / self.config.grad_acc_steps

                loss.backward()
                batch_loss.append(loss.item())

            nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_norm)

            self.optimizer.step()
            self.scheduler.step()

            t.set_description(f"Step {global_step}: {sum(batch_loss): .4f}")

    def save(self):
        self.model.save_pretrained(self.save_directory)
        self.tokenizer.save_pretrained(self.save_directory)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('-f', type=str, required=True)
    parser.add_argument('--o-ckpt', type=str, required=True)
    parser.add_argument('config_paths', nargs='*')
    args = parser.parse_args()

    for config_path in args.config_paths:
        gin.parse_config_file(config_path)
    gin.finalize()

    trainer = SFTTrainer(args.f, args.o_ckpt)
    trainer.train()
    trainer.save()


if __name__ == '__main__':
    main()

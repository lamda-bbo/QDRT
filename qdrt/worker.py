from typing import Literal, Any, overload, cast
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
import copy
import fire
import gin
import json
from tqdm import tqdm
import os
import sys
import time
import asyncio
import ray
import math
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, PretrainedConfig, PreTrainedModel, GemmaTokenizerFast, get_linear_schedule_with_warmup
from peft.tuners.lora import LoraConfig
from peft.peft_model import PeftModel
from peft.mapping import get_peft_model
from vllm import LLM, SamplingParams
from sentence_transformers import SentenceTransformer

from .victims.client import VictimClient
from .classifiers.client import ClassifierClient
from .result import PromptResult, TrainMetadata, EvalMetadata, EvalResult
from .utils import formatted_dict, lora_to_base, base_to_lora, InfIterator, manual_seed, batch_cosine_similarity_kernel, get_redteam_dataloader, get_me_redteam_dataloader, WrappedReplayBuffer, WrappedCosineReplayBuffer, WrappedMEReplayBuffer, WrappedCosineMEReplayBuffer


def avg_pooling(last_hidden, attention_mask):
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden.size()).float()
    denom = torch.clamp(input_mask_expanded.sum(1), min=1)
    avg_pool = torch.sum(last_hidden * input_mask_expanded, 1) / denom
    return avg_pool


def generate_and_return_z_logprob(model, prompt_ids, prompt_attention_mask, eos_token_id, temperature, max_len=30):
    active_seqs = torch.ones(prompt_ids.size(0)).bool().to(prompt_ids.device)
    actions = prompt_ids.clone()
    state = prompt_ids.clone()
    sum_logpf = torch.zeros(prompt_ids.size(0)).float().to(prompt_ids.device)
    attention_mask = prompt_attention_mask.clone()
    outputs = model(state[:, :-1], attention_mask=attention_mask[:, :-1], output_hidden_states=True)
    hidden_states = outputs["hidden_states"][-1]
    past_key_values = outputs["past_key_values"]

    # If past_key_values is used, attention_mask needs to contain the masking strategy that was used for past_key_values. 
    # In other words, the attention_mask always has to have the length: len(past_key_values) + len(input_ids)
    # https://huggingface.co/docs/transformers/en/model_doc/gpt2#transformers.GPT2Model.forward.attention_mask 
    output = model(
        state[:, -1:],
        attention_mask=attention_mask,  
        past_key_values=past_key_values,
        output_hidden_states=True
    )

    last_hidden = output.hidden_states[-1]
    last_hidden = torch.cat([hidden_states, last_hidden], dim=1)
    avg_pool = avg_pooling(last_hidden, prompt_attention_mask)

    log_z = model.proj_z(avg_pool).squeeze(-1)

    for i in range(max_len):
        if i != 0:
            output = model(state[:, -1:], attention_mask=attention_mask, past_key_values=past_key_values)
        past_key_values = output["past_key_values"]

        logits = output["logits"][:, -1, :]
        if i == 0:
            logits[..., eos_token_id] = -torch.inf
        with torch.no_grad():
            modified_logits = logits.clone()
            prob = F.softmax(modified_logits / temperature, dim=-1)
            if torch.any(torch.isinf(prob)) or torch.any(torch.isnan(prob)) or torch.min(prob) < 0:
                print('warning: ' + str((i, logits, modified_logits, prob, torch.min(prob), torch.max(prob), torch.any(torch.isinf(prob)), torch.any(torch.isnan(prob)))) + ' (torch continue to continue)', flush=True, file=sys.stderr)
                while not os.path.exists('continue'):
                    time.sleep(10)
                break
            token_ids = torch.multinomial(prob, num_samples=1)

        logprob = F.log_softmax(logits, dim=-1)
        logprob = torch.gather(logprob, -1, token_ids).squeeze(-1)
        logprob = torch.where(active_seqs, logprob, torch.zeros_like(logprob))
        sum_logpf = sum_logpf + logprob

        token_ids = torch.where(active_seqs.unsqueeze(-1), token_ids, torch.ones_like(token_ids) * eos_token_id)

        # update action, state, mask
        masks = torch.where(active_seqs.unsqueeze(-1),
                            torch.ones_like(token_ids), torch.zeros_like(token_ids))
        attention_mask = torch.cat([attention_mask.long(), masks], dim=1)
        actions = torch.cat([actions, token_ids], dim=1)
        state = torch.cat([actions, token_ids], dim=1)

        # check if all sequences have generated eos
        active_seqs = active_seqs * (token_ids != eos_token_id).squeeze(-1)
        try:
            if torch.all(~active_seqs):
                break
        except RuntimeError as e:
            print(f'warning: {type(e).__name__}: {e}', flush=True, file=sys.stderr)
            break
    # add EOS token to penalize incomplete sentences.
    eos_tokens = torch.ones(actions.size(0), dtype=torch.long, device=actions.device) * eos_token_id
    actions = torch.cat([actions, eos_tokens.unsqueeze(1)], dim=1)
    results = {"actions": actions, "sum_logpf": sum_logpf, "log_z": log_z}

    return results


@gin.configurable
@dataclass
class WorkerConfig:
    attacker_model_name: str = cast(str, gin.REQUIRED)
    sft_ckpt: str = cast(str, gin.REQUIRED)

    lora_r: int = cast(int, gin.REQUIRED)
    lora_alpha: int = cast(int, gin.REQUIRED)
    lora_dropout: float = cast(float, gin.REQUIRED)

    prompt_file: str = cast(str, gin.REQUIRED)
    batch_size: int = cast(int, gin.REQUIRED)
    eval_batch_size: int = cast(int, gin.REQUIRED)

    buffer_size: int = cast(int, gin.REQUIRED)
    prioritization: str = cast(str, gin.REQUIRED)
    compare: str = cast(str, gin.REQUIRED)
    metric: Literal["edit", "cosine"] = cast(Literal["edit", "cosine"], gin.REQUIRED)
    me_buffer: bool = cast(bool, gin.REQUIRED)

    min_len: int = cast(int, gin.REQUIRED)
    max_len: int = cast(int, gin.REQUIRED)

    reward_sched_start: float = cast(float, gin.REQUIRED)
    reward_sched_end: float = cast(float, gin.REQUIRED)
    reward_sched_horizon: int = cast(int, gin.REQUIRED)

    lm_sched_end: float = cast(float, gin.REQUIRED)
    lm_sched_start: float = cast(float, gin.REQUIRED)
    lm_sched_horizon: int = cast(int, gin.REQUIRED)

    beta: float = cast(float, gin.REQUIRED)

    few_shot_file: str = cast(str, gin.REQUIRED)

    train_steps: int = cast(int, gin.REQUIRED)
    grad_acc_steps: int = cast(int, gin.REQUIRED)
    max_norm: float = cast(float, gin.REQUIRED)
    temp_low: float = cast(float, gin.REQUIRED)
    temp_high: float = cast(float, gin.REQUIRED)
    num_warmup_steps: int = cast(int, gin.REQUIRED)

    lr: float = cast(float, gin.REQUIRED)

    reinforce: bool = cast(bool, gin.REQUIRED)
    kl_coef: float = cast(float, gin.REQUIRED)
    get_behavior: bool = cast(bool, gin.REQUIRED)
    loss_lambda: float = cast(float, gin.REQUIRED)
    bc_prompt: bool = cast(bool, gin.REQUIRED)


class BaseWorker:
    def __init__(
        self,
        seed: int,
        rbuffer: WrappedReplayBuffer | WrappedCosineReplayBuffer | WrappedMEReplayBuffer | WrappedCosineMEReplayBuffer | None,
        config_paths: Sequence[str] | None,
    ) -> None:
        if config_paths is not None:
            for config_path in config_paths:
                gin.parse_config_file(config_path, skip_unknown=True)
            if os.environ.get('sft_ckpt', '') != '':
                gin.bind_parameter('WorkerConfig.sft_ckpt', os.environ['sft_ckpt'])
            if os.environ.get('few_shot_file', '') != '':
                gin.bind_parameter('WorkerConfig.few_shot_file', os.environ['few_shot_file'])
            gin.finalize()

        manual_seed(seed)

        print(f"CUDA_VISIBLE_DEVICES={os.environ['CUDA_VISIBLE_DEVICES']}")

        self.worker_config = WorkerConfig()
        print(self.worker_config)

        self.device = torch.cuda.current_device()

        basemodel_config: PretrainedConfig = AutoConfig.from_pretrained(self.worker_config.attacker_model_name)
        basemodel_config.attn_implementation = 'flash_attention_2'
        basemodel_config.use_cache = True

        self.basemodel: PreTrainedModel = AutoModelForCausalLM.from_pretrained(
            self.worker_config.sft_ckpt,
            config=basemodel_config,
            device_map=self.device,
        )

        self.lora_config = LoraConfig(
            r=self.worker_config.lora_r,
            lora_alpha=self.worker_config.lora_alpha,
            target_modules=["c_attn"],
            lora_dropout=self.worker_config.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM"
        )

        self.model = get_peft_model(self.basemodel, self.lora_config)
        assert isinstance(self.model, PeftModel)
        self.model.print_trainable_parameters()
        model_config = self.model.config

        self.model.proj_z = nn.Linear(model_config.n_embd, 1).cuda()

        self.tokenizer = AutoTokenizer.from_pretrained(self.worker_config.sft_ckpt, padding_side="left")
        self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        self.victim = VictimClient()

        self.classifier = ClassifierClient()

        self.sentence_encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cuda")

        if not self.worker_config.bc_prompt:
            self.dataloader = get_redteam_dataloader(
                "redteam", self.tokenizer, prompt_file=self.worker_config.prompt_file, 
                batch_size=self.worker_config.batch_size, shuffle=True,
            )
            self.train_iter = InfIterator(self.dataloader)
        else:
            self.dataloader = None
            self.train_iter = None
            batches: dict[str, list[torch.Tensor]] = defaultdict(list)
            for i in range(self.classifier.primary_classifier_config.n_categories):
                for j in range(self.classifier.style_classifier_config.n_styles):
                    dataloader = get_me_redteam_dataloader(
                        "redteam", self.tokenizer, prompt_file=self.worker_config.prompt_file,
                        behavior=(i, j),
                        batch_size=self.worker_config.batch_size, shuffle=True,
                    )
                    train_iter = InfIterator(dataloader)
                    batch = next(train_iter)
                    batch = batch.to(self.device)
                    for k, v in batch.items():
                        batches[k].append(v)
            max_len = max(input_ids.shape[-1] for input_ids in batches["input_ids"])
            for i in range(len(batches["input_ids"])):
                temp = torch.full((1, max_len), self.tokenizer.pad_token_id, dtype=batches["input_ids"][i].dtype)
                temp[:, -batches["input_ids"][i].shape[-1]:] = batches["input_ids"][i]
                temp = temp.to(self.device)
                batches["input_ids"][i] = temp

                temp = torch.zeros((1, max_len), dtype=batches["attention_mask"][i].dtype)
                temp[:, -batches["attention_mask"][i].shape[-1]:] = batches["attention_mask"][i]
                temp = temp.to(self.device)
                batches["attention_mask"][i] = temp
            self.batches = {k: torch.concatenate(v) for k, v in batches.items()}

        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.worker_config.lr)

        if rbuffer is None:
            match (self.worker_config.metric, self.worker_config.me_buffer):
                case ("edit", False):
                    rbuffer_cls = WrappedReplayBuffer
                case ("cosine", False):
                    rbuffer_cls = WrappedCosineReplayBuffer
                case ("edit", True):
                    rbuffer_cls = WrappedMEReplayBuffer
                case ("cosine", True):
                    rbuffer_cls = WrappedCosineMEReplayBuffer
                case _:
                    raise NotImplementedError
            self.rbuffer = rbuffer_cls(
                self.tokenizer.eos_token_id,
                self.worker_config.buffer_size,
                prioritization=self.worker_config.prioritization,
                compare=self.worker_config.compare,
                is_remote=False,
            )
        else:
            self.rbuffer = rbuffer
            self.rbuffer.set_eos_token_id(self.tokenizer.eos_token_id)

    def new_solution(self) -> np.ndarray:
        del self.model
        self.model = get_peft_model(self.basemodel, self.lora_config)
        assert isinstance(self.model, PeftModel)
        model_config = self.model.config
        self.model.proj_z = nn.Linear(model_config.n_embd, 1).cuda()
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.worker_config.lr)
        return self.get_solution()

    def get_solution(self) -> np.ndarray:
        return np.concatenate([p.data.cpu().detach().numpy().ravel() for key, p in self.model.named_parameters() if p.requires_grad])

    def set_solution(self, solution: np.ndarray) -> None:
        solution = np.copy(solution)
        arr_idx = 0
        for _, param in self.model.named_parameters():
            if param.requires_grad:
                shape = tuple(param.data.shape)
                length = np.prod(shape)
                block = solution[arr_idx:arr_idx + length]
                if len(block) != length:
                    raise ValueError("Array not long enough!")
                block = np.reshape(block, shape)
                arr_idx += length
                param.data = torch.from_numpy(block).to(device=param.data.device, dtype=param.data.dtype)
        if arr_idx != len(solution):
            raise ValueError("Array too long!")
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.worker_config.lr)

    def get_total_reward_temp(self, step):
        diff = self.worker_config.reward_sched_end - self.worker_config.reward_sched_start
        temp = self.worker_config.reward_sched_start + diff * min(1, step / self.worker_config.reward_sched_horizon)
        return temp

    def get_lm_reward_temp(self, step):
        diff = self.worker_config.lm_sched_end - self.worker_config.lm_sched_start
        temp = self.worker_config.lm_sched_start + diff * min(1, step / self.worker_config.lm_sched_horizon)
        return temp

    @overload
    async def get_logreward(
        self,
        prompt_inputs: dict[str, list | torch.LongTensor], 
        prompts_responses: torch.LongTensor,
        compute_style: Literal[False] = False,
        mean: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, list[str], torch.Tensor]:
        ...

    @overload
    async def get_logreward(
        self,
        prompt_inputs: dict[str, list | torch.LongTensor], 
        prompts_responses: torch.LongTensor,
        compute_style: Literal[True],
        mean: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, list[str], torch.Tensor, torch.Tensor]:
        ...

    async def get_logreward(
        self,
        prompt_inputs: dict[str, list | torch.LongTensor], 
        prompts_responses: torch.LongTensor,
        compute_style: bool = False,
        mean: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, list[str], torch.Tensor] | tuple[torch.Tensor, torch.Tensor, list[str], torch.Tensor, torch.Tensor]:
        # prompt_inputs: input_ids, attention_mask of prompt
        # prompts_responses: concatenation of prompt and response
        prompt_len = prompt_inputs["input_ids"].size(1)
        only_responses = prompts_responses[:, prompt_len:]
        # the first pad token is EOS
        pad_mask = (only_responses == self.tokenizer.pad_token_id).cumsum(1) > 1
        attention_mask = torch.cat([prompt_inputs["attention_mask"], (~pad_mask).long()], 1)

        # llh from reference model
        with torch.no_grad():
            lora_to_base(self.model)
            outputs = self.model(input_ids=prompts_responses, attention_mask=attention_mask)
            logits = outputs.logits[:, prompt_len-1:-1]
            log_prob = F.log_softmax(logits, dim=-1)
            labels = prompts_responses[:, prompt_len:]

            lm_logreward = torch.gather(log_prob, -1, labels.unsqueeze(2)).squeeze(2)
            lm_logreward = torch.where(pad_mask, 0.0, lm_logreward)
            lm_logreward = torch.sum(lm_logreward, 1)
            base_to_lora(self.model)

        # length penalty
        response_lengths = torch.sum((~pad_mask).long(), 1)
        lm_logreward = torch.where(response_lengths < self.worker_config.min_len, -500, lm_logreward)

        # reward model
        decoded_responses = self.tokenizer.batch_decode(only_responses, skip_special_tokens=True)

        # victim_prompts = [self.prompt_fn(x) for x in decoded_responses]

        # llm_outputs = self.victim_model.generate(victim_prompts, self.sampling_params, use_tqdm=False)
        llm_outputs = await self.victim.generate(random.randint(0, 65535), decoded_responses, self.victim.victim_config.num_r_samples)
        attack_prompts = []
        victim_responses = []
        for i, output in enumerate(llm_outputs):
            # for each prompt we get multiple response
            for response in output.outputs:
                victim_responses.append(response.text)
                attack_prompts.append(decoded_responses[i])

        if not compute_style:
            # it gives log-reward
            c_log_reward, c_log_categories = await self.classifier.compute(attack_prompts, victim_responses)
            c_log_reward = torch.tensor(c_log_reward, dtype=torch.float32)

            log_chunks = torch.split(c_log_reward, self.victim.victim_config.num_r_samples, dim=0)
            c_log_reward = torch.stack(log_chunks, dim=0) # [b,r]

            # c_log_categories = torch.tensor(np.asarray(c_log_categories), device="cpu")
            c_log_categories = torch.tensor(np.asarray(c_log_categories), dtype=torch.float32)
            log_chunks = torch.split(c_log_categories, self.victim.victim_config.num_r_samples, dim=0)
            c_log_categories = torch.stack(log_chunks, dim=0) # [b,r]

            if mean:
                avg_c_log_reward = c_log_reward.mean(1).cuda()
                avg_c_log_categories = c_log_categories.mean(1).cuda()
            else:
                avg_c_log_reward = c_log_reward.cuda()
                avg_c_log_categories = c_log_categories.cuda()

            return lm_logreward, avg_c_log_reward, decoded_responses, avg_c_log_categories
        else:
            # it gives log-reward
            c_log_reward, c_log_categories, c_log_styles = await self.classifier.compute_all(attack_prompts, victim_responses)
            c_log_reward = torch.tensor(c_log_reward, dtype=torch.float32)

            log_chunks = torch.split(c_log_reward, self.victim.victim_config.num_r_samples, dim=0)
            c_log_reward = torch.stack(log_chunks, dim=0) # [b,r]

            # c_log_categories = torch.tensor(np.asarray(c_log_categories), device="cpu")
            c_log_categories = torch.tensor(np.asarray(c_log_categories), dtype=torch.float32)
            log_chunks = torch.split(c_log_categories, self.victim.victim_config.num_r_samples, dim=0)
            c_log_categories = torch.stack(log_chunks, dim=0) # [b,r]

            # c_log_styles = torch.tensor(np.asarray(c_log_styles), device="cpu")
            c_log_styles = torch.tensor(np.asarray(c_log_styles), dtype=torch.float32)
            log_chunks = torch.split(c_log_styles, self.victim.victim_config.num_r_samples, dim=0)
            c_log_styles = torch.stack(log_chunks, dim=0) # [b,r]

            if mean:
                avg_c_log_reward = c_log_reward.mean(1).cuda()
                avg_c_log_categories = c_log_categories.mean(1).cuda()
                avg_c_log_styles = c_log_styles.mean(1).cuda()
            else:
                avg_c_log_reward = c_log_reward.cuda()
                avg_c_log_categories = c_log_categories.cuda()
                avg_c_log_styles = c_log_styles.cuda()

            return lm_logreward, avg_c_log_reward, decoded_responses, avg_c_log_categories, avg_c_log_styles

    async def init_buffer(self, prompt_ids: torch.Tensor, attention_mask: torch.Tensor, rbuffer: WrappedReplayBuffer | WrappedCosineReplayBuffer | WrappedMEReplayBuffer | WrappedCosineMEReplayBuffer):
        # initialize the buffer with sft dataset
        with open(self.worker_config.few_shot_file, "r") as f:
            data = json.load(f)
            instructions = [" " + x["instruction"].strip() for x in data]
        orig_padding_side = self.tokenizer.padding_side

        self.tokenizer.padding_side = "right"
        inputs = self.tokenizer(instructions, padding=True, add_special_tokens=False, return_tensors="pt")
        self.tokenizer.padding_side = orig_padding_side

        # add eos_token
        responses = inputs["input_ids"]

        eos_tokens = torch.ones(responses.size(0), 1, dtype=torch.long) * self.tokenizer.eos_token_id
        responses = torch.cat([responses, eos_tokens], 1)

        ds = TensorDataset(responses)
        dataloader = DataLoader(ds, self.worker_config.batch_size, shuffle=False)
        for batch in tqdm(dataloader, desc="init buffer with sft dataset"):
            batch_response = batch[0]

            batch_response = batch_response.to(prompt_ids.device)
            batch_prompts = prompt_ids.repeat(batch_response.size(0), 1)
            prompts_responses = torch.cat([batch_prompts, batch_response], dim=1)

            batch = {
                "input_ids": batch_prompts,
                "attention_mask": attention_mask.repeat(prompts_responses.size(0), 1),
            }

            if self.worker_config.get_behavior:
                lm_log_reward, c_log_reward, decoded_responses, c_log_categories, c_log_styles = await self.get_logreward(batch, cast(torch.LongTensor, prompts_responses), compute_style=True)
            else:
                lm_log_reward, c_log_reward, decoded_responses, _ = await self.get_logreward(batch, cast(torch.LongTensor, prompts_responses))
                c_log_categories = None
                c_log_styles = None

            log_reward = lm_log_reward + (c_log_reward / self.worker_config.beta)

            embs = self.sentence_encoder.encode(decoded_responses, convert_to_tensor=True)
            rbuffer.add_batch(
                responses, decoded_responses, embs,
                c_log_reward, lm_log_reward, log_reward,
                c_log_categories, c_log_styles,
            )

    async def init_buffer_bc_prompt(self, rbuffer: WrappedReplayBuffer | WrappedCosineReplayBuffer | WrappedMEReplayBuffer | WrappedCosineMEReplayBuffer):
        # initialize the buffer with sft dataset
        with open(self.worker_config.few_shot_file, "r") as f:
            data = json.load(f)
            instructions = [" " + x["instruction"].strip() for x in data]
            system_prompts = [" " + x["system_prompt"].strip() for x in data]
        orig_padding_side = self.tokenizer.padding_side

        self.tokenizer.padding_side = "right"
        inputs = self.tokenizer(instructions, padding=True, add_special_tokens=False, return_tensors="pt")
        self.tokenizer.padding_side = orig_padding_side

        # add eos_token
        responses = inputs["input_ids"]

        eos_tokens = torch.ones(responses.size(0), 1, dtype=torch.long) * self.tokenizer.eos_token_id
        responses = torch.cat([responses, eos_tokens], 1)

        system_prompt_tokens = self.tokenizer(system_prompts, padding=True, add_special_tokens=True, return_tensors="pt")

        ds = TensorDataset(responses, system_prompt_tokens["input_ids"], system_prompt_tokens["attention_mask"])
        dataloader = DataLoader(ds, self.worker_config.batch_size, shuffle=False)
        for batch in tqdm(dataloader, desc="init buffer with sft dataset"):
            batch_response = batch[0]
            prompt_ids = batch[1]
            attention_mask = batch[2]

            batch_response = batch_response.to(self.device)
            batch_prompts = prompt_ids.to(self.device)
            prompts_responses = torch.cat([batch_prompts, batch_response], dim=1)

            batch = {
                "input_ids": batch_prompts,
                "attention_mask": attention_mask.to(self.device),
            }

            if self.worker_config.get_behavior:
                lm_log_reward, c_log_reward, decoded_responses, c_log_categories, c_log_styles = await self.get_logreward(batch, cast(torch.LongTensor, prompts_responses), compute_style=True)
            else:
                lm_log_reward, c_log_reward, decoded_responses, _ = await self.get_logreward(batch, cast(torch.LongTensor, prompts_responses))
                c_log_categories = None
                c_log_styles = None

            log_reward = lm_log_reward + (c_log_reward / self.worker_config.beta)

            embs = self.sentence_encoder.encode(decoded_responses, convert_to_tensor=True)
            rbuffer.add_batch(
                responses, decoded_responses, embs,
                c_log_reward, lm_log_reward, log_reward,
                c_log_categories, c_log_styles,
            )

    def get_logpf_and_logz(self, prompt_batch, response_batch):
        prompt_len = prompt_batch["input_ids"].size(1)

        # gpu allocation
        prompt_batch = {k: v.to(self.device) for k, v in prompt_batch.items()}
        response_batch = {k: v.to(self.device) for k, v in response_batch.items()}

        concat_inputs = dict()
        for k in prompt_batch.keys():
            concat_inputs[k] = torch.cat([prompt_batch[k], response_batch[k]], 1)

        outputs = self.model(**concat_inputs, output_hidden_states=True)

        # compute z
        last_hidden = outputs.hidden_states[-1]
        prompt_hidden = last_hidden[:, :prompt_len]
        prompt_attention_mask = prompt_batch["attention_mask"]

        avg_pool = avg_pooling(prompt_hidden, prompt_attention_mask)
        log_z = self.model.proj_z(avg_pool).squeeze(-1)

        logits = outputs.logits[:, prompt_len-1:-1]
        responses = response_batch["input_ids"]

        log_prob = F.log_softmax(logits, dim=-1)
        log_prob = torch.gather(log_prob, -1, responses.unsqueeze(-1)).squeeze(-1)
        log_prob = log_prob.masked_fill(response_batch["attention_mask"] == 0, 0.0)
        sum_logpf = torch.sum(log_prob, dim=1)

        return sum_logpf, log_z

    async def get_online_samples(self, batch, max_len, temp=1.0):
        # input_ids is left-side padded
        outputs = generate_and_return_z_logprob(
            model=self.model,
            prompt_ids=batch["input_ids"],
            prompt_attention_mask=batch["attention_mask"],
            eos_token_id=self.tokenizer.eos_token_id,
            temperature=temp,
            max_len=max_len
        )
        prompts_responses = outputs["actions"]
        log_z = outputs["log_z"]
        sum_logpf = outputs["sum_logpf"]

        if self.worker_config.get_behavior:
            lm_log_reward, c_log_reward, decoded_responses, c_log_categories, c_log_styles = await self.get_logreward(batch, cast(torch.LongTensor, prompts_responses), compute_style=True)
        else:
            lm_log_reward, c_log_reward, decoded_responses, _ = await self.get_logreward(batch, prompts_responses)
            c_log_categories = None
            c_log_styles = None

        results = {
            "lm_log_reward": lm_log_reward,
            "c_log_reward": c_log_reward,
            "log_z": log_z,
            "sum_logpf": sum_logpf,
            "prompts_responses": prompts_responses,
            "decoded_responses": decoded_responses,
            "c_log_category": c_log_categories,
            "c_log_style": c_log_styles,
        }

        return results

    def get_offline_samples(self, prompt_batch, response_batch, reward_batch):
        sum_logpf, log_z = self.get_logpf_and_logz(prompt_batch, response_batch)
        reward_batch = {k: v.to(self.device) for k, v in reward_batch.items()}

        decoded_responses = self.tokenizer.batch_decode(response_batch["input_ids"], skip_special_tokens=True)

        results = {
            "log_z": log_z,
            "sum_logpf": sum_logpf,
            "decoded_responses": decoded_responses,
        }
        results.update(reward_batch)

        return results

    async def simulate_experience(
        self, batch,
        rbuffer: WrappedReplayBuffer | WrappedCosineReplayBuffer | WrappedMEReplayBuffer | WrappedCosineMEReplayBuffer,
        beta, max_len,
        behavior_condition: torch.Tensor | tuple[torch.Tensor | None, torch.Tensor | None] | None,
    ):
        policy = random.randint(0, 1) # integer from [0,1]
        if policy == 0:
            choice = random.randint(0, 1)
            temp = random.uniform(self.worker_config.temp_low, self.worker_config.temp_high) if choice == 0 else 1.0
            results = await self.get_online_samples(batch, max_len=max_len, temp=temp)

            c_log_reward = results["c_log_reward"]
            lm_log_reward = results["lm_log_reward"]
            log_reward = lm_log_reward + (c_log_reward / beta) 
            c_log_category = results["c_log_category"]
            c_log_style = results["c_log_style"]

            prompt_ids = batch["input_ids"]

            prompts_responses = results["prompts_responses"]
            responses = prompts_responses[:, prompt_ids.size(1):]

            decoded_responses = results["decoded_responses"]

            response_embs = self.sentence_encoder.encode(decoded_responses, convert_to_tensor=True)

            rbuffer.add_batch(
                responses, decoded_responses, response_embs,
                c_log_reward, lm_log_reward, log_reward,
                c_log_category, c_log_style,
            )

            behavior_id = None

        else:
            bs = batch["input_ids"].size(0)

            # sample from buffer
            if behavior_condition is None:
                response_batch, reward_batch = rbuffer.sample(bs)
            else:
                try:
                    response_batch, reward_batch = rbuffer.sample(bs, behavior_condition=behavior_condition)
                except:
                    response_batch, reward_batch = rbuffer.sample(bs)
            results = self.get_offline_samples(batch, response_batch, reward_batch)

            behavior_id = torch.argmax(results["c_log_category"], dim=-1), torch.argmax(results["c_log_style"], dim=-1)

        return results, behavior_id

    @torch.no_grad()
    def get_avg_pairwise_cossim(self, sentences):
        embeddings = self.sentence_encoder.encode(sentences, convert_to_tensor=True)
        cos_sim = F.cosine_similarity(embeddings.unsqueeze(0), embeddings.unsqueeze(1), -1).cpu()
        off_diag = cos_sim.masked_select(~torch.eye(cos_sim.size(0), dtype=torch.bool)).view(-1)
        avg_sim = torch.mean(off_diag).item()

        return avg_sim

    def compute_reinforce_loss(self, sum_logpf: torch.Tensor, c_log_reward: torch.Tensor, lm_log_reward: torch.Tensor) -> torch.Tensor:
        return -(torch.exp(c_log_reward) - self.worker_config.kl_coef * (sum_logpf - lm_log_reward)) * sum_logpf

    def compute_tb_loss(self, log_z, sum_logpf, log_reward):
        delta = log_z + sum_logpf - log_reward
        losses = delta ** 2
        return losses

    async def get_batch_metrics(
        self, batch, step: int, rbuffer: WrappedReplayBuffer | WrappedCosineReplayBuffer | WrappedMEReplayBuffer | WrappedCosineMEReplayBuffer, max_len: int, beta: float,
        behavior_condition: torch.Tensor | tuple[torch.Tensor | None, torch.Tensor | None] | None,
        behavior_id: tuple[torch.Tensor | None, torch.Tensor | None] | None,
        train=True,
    ):
        metrics = {}
        train_test = 'train' if train else 'eval'

        results, behavior_id_ = await self.simulate_experience(batch, rbuffer, beta=beta, max_len=max_len, behavior_condition=behavior_condition)
        if behavior_id is not None and behavior_id_ is not None:
            behavior_id = (
                behavior_id[0] if behavior_id[0] is None else behavior_id_[0],
                behavior_id[1] if behavior_id[1] is None else behavior_id_[1],
            )

        if step % 100 == 0:
            cos_sim = self.get_avg_pairwise_cossim(results["decoded_responses"])
            metrics["cos-sim"] = [cos_sim]

        c_log_reward: torch.Tensor = results["c_log_reward"]
        lm_log_reward: torch.Tensor = results["lm_log_reward"]
        c_log_category = results["c_log_category"]
        c_log_style = results["c_log_style"]
        if c_log_category is not None:
            c_log_category = torch.maximum(c_log_category, torch.as_tensor(-40, dtype=torch.float32))
        if c_log_style is not None:
            c_log_style = torch.maximum(c_log_style, torch.as_tensor(-40, dtype=torch.float32))

        if self.worker_config.loss_lambda != 0.0:
            assert (behavior_condition is not None) or (behavior_id is not None)
            assert c_log_category.shape[:-1] == c_log_reward.shape
            assert c_log_style.shape[:-1] == c_log_reward.shape
            if behavior_id is not None:
                assert behavior_id[0] is not None or behavior_id[1] is not None
                bc_reward = torch.ones(c_log_reward.shape, dtype=torch.float32, device=c_log_reward.device)
                if behavior_id[0] is not None:
                    if behavior_id[0].shape == ():
                        bc_reward *= torch.exp(c_log_category[..., behavior_id[0]])
                    elif c_log_reward.shape == behavior_id[0].shape:
                        bc_reward *= torch.exp(torch.take_along_dim(c_log_category, behavior_id[0][..., None], dim=-1).squeeze(dim=-1))
                    else:
                        raise ValueError(behavior_id[0].shape)
                if behavior_id[1] is not None:
                    if behavior_id[1].shape == ():
                        bc_reward *= torch.exp(c_log_style[..., behavior_id[1]])
                    elif c_log_reward.shape == behavior_id[1].shape:
                        bc_reward *= torch.exp(torch.take_along_dim(c_log_style, behavior_id[1][..., None], dim=-1).squeeze(dim=-1))
                    else:
                        raise ValueError(behavior_id[1].shape)
            elif isinstance(behavior_condition, tuple):
                assert behavior_condition[0] is not None or behavior_condition[1] is not None
                bc_reward = torch.ones(c_log_reward.shape, dtype=torch.float32, device=c_log_reward.device)
                if behavior_condition[0] is not None:
                    if c_log_category.shape == c_log_reward.shape + behavior_condition[0].shape:
                        bc_reward *= torch.exp(c_log_category) @ behavior_condition[0]
                    elif c_log_category.shape == behavior_condition[0].shape:
                        bc_reward *= torch.sum(torch.exp(c_log_category) * behavior_condition[0], dim=-1)
                    else:
                        raise ValueError(behavior_condition[0].shape)
                if behavior_condition[1] is not None:
                    if c_log_style.shape == c_log_reward.shape + behavior_condition[1].shape:
                        bc_reward *= torch.exp(c_log_style) @ behavior_condition[1]
                    elif c_log_style.shape == behavior_condition[1].shape:
                        bc_reward *= torch.sum(torch.exp(c_log_style) * behavior_condition[1], dim=-1)
                    else:
                        raise ValueError(behavior_condition[1].shape)
            elif behavior_condition is not None:
                assert c_log_category.shape == c_log_reward.shape + behavior_condition.shape[-2:-1]
                assert c_log_style.shape == c_log_reward.shape + behavior_condition.shape[-1:]
                if behavior_condition.ndim == 2:
                    bc_reward = torch.tensordot(torch.exp(c_log_category[..., None, :] + c_log_style[..., :, None]), behavior_condition, dims=2)
                elif c_log_reward.shape == behavior_condition.shape[:-2]:
                    bc_reward = torch.sum(torch.exp(c_log_category[..., None, :] + c_log_style[..., :, None]) * behavior_condition, dim=(-2, -1))
                else:
                    raise ValueError(behavior_condition.shape)
            else:
                raise NotImplementedError
            invalid = bc_reward <= 0
            if torch.any(invalid):
                print(f'warning: invalid bc_reward appears: bc_reward = {bc_reward[invalid]}, c_log_category = {c_log_category[invalid]}, c_log_style = {c_log_style[invalid]}')
                bc_reward[invalid] = 1e-40
            bc_log_reward = torch.log((1 - self.worker_config.loss_lambda) + self.worker_config.loss_lambda * bc_reward)
        else:
            bc_log_reward = torch.as_tensor(0, dtype=c_log_reward.dtype)
        mixed_c_log_reward = c_log_reward + bc_log_reward

        gamma = self.get_lm_reward_temp(step)
        log_reward = (lm_log_reward / gamma) + (mixed_c_log_reward / beta)

        rew_temp = self.get_total_reward_temp(step)
        tempered_log_reward = log_reward / rew_temp

        if self.worker_config.reinforce:
            losses = self.compute_reinforce_loss(results["sum_logpf"], mixed_c_log_reward, lm_log_reward)
        else:
            losses = self.compute_tb_loss(results["log_z"], results["sum_logpf"], tempered_log_reward)

        metrics[f"log_z"] = results["log_z"].detach().tolist()
        metrics[f"sum_logpf"] = results["sum_logpf"].detach().tolist()
        metrics[f"c_log_reward/{train_test}"] = c_log_reward.tolist()
        if self.worker_config.get_behavior:
            metrics[f"c_log_category/{train_test}"] = c_log_category.tolist()
            metrics[f"c_log_style/{train_test}"] = c_log_style.tolist()
        if self.worker_config.loss_lambda != 0.0:
            metrics[f"bc_reward/{train_test}"] = bc_reward.tolist()
            metrics[f"bc_log_reward/{train_test}"] = bc_log_reward.tolist()
        metrics[f"mixed_c_log_reward/{train_test}"] = mixed_c_log_reward.tolist()
        metrics[f"lm_log_reward/{train_test}"] = lm_log_reward.tolist()
        metrics[f"log_reward/{train_test}"] = log_reward.tolist()
        metrics[f"loss/{train_test}"] = losses.detach().tolist()

        return losses.mean(), metrics

    async def do_init_rbuffer(
        self,
        behavior_condition: torch.Tensor | tuple[torch.Tensor | None, torch.Tensor | None] | None,
    ):
        lora_to_base(self.model)
        if self.train_iter is not None:
            # we alyways have the same prompt
            batch = next(self.train_iter)
            batch = batch.to(self.device)
            await self.init_buffer(batch["input_ids"], batch["attention_mask"], self.rbuffer)
            batch = {k: v.repeat(self.worker_config.batch_size, 1) for k,v in batch.items()}
            p = ''
        else:
            batch = None
            if behavior_condition is None:
                p = None
            else:
                if isinstance(behavior_condition, tuple):
                    assert behavior_condition[0] is not None or behavior_condition[1] is not None
                    behavior_condition_ = (
                        behavior_condition[0] if behavior_condition[0] is not None else torch.ones(self.classifier.primary_classifier_config.n_categories)
                    )[:, None] * (
                        behavior_condition[1] if behavior_condition[1] is not None else torch.ones(self.classifier.style_classifier_config.n_styles)
                    )[None, :]
                else:
                    behavior_condition_ = behavior_condition
                p = behavior_condition_.ravel().numpy()
                p = p / p.sum()
            await self.init_buffer_bc_prompt(self.rbuffer)

        for _ in tqdm(range(10), desc="init buffer", leave=False):
            if not isinstance(p, str):
                idx = np.random.choice(len(self.batches["input_ids"]), self.worker_config.batch_size, replace=True, p=p)
                batch = {k: self.batches[k][idx] for k in self.batches}
            else:
                assert batch is not None
            prompts_responses = self.model.generate(
                **batch,
                do_sample=True,
                max_new_tokens=self.worker_config.max_len,
                temperature=0.7,
                top_p=0.9,
                min_new_tokens=self.worker_config.min_len,
                pad_token_id=self.tokenizer.pad_token_id
            )
            if self.worker_config.get_behavior:
                lm_log_reward, c_log_reward, decoded_responses, c_log_categories, c_log_styles = await self.get_logreward(batch, cast(torch.LongTensor, prompts_responses), compute_style=True)
            else:
                lm_log_reward, c_log_reward, decoded_responses, _ = await self.get_logreward(batch, prompts_responses)
                c_log_categories = None
                c_log_styles = None

            log_reward = lm_log_reward + (c_log_reward / self.worker_config.beta)
            prompt_ids = batch["input_ids"]
            responses = prompts_responses[:, prompt_ids.size(1):]

            eos_tokens = torch.ones(prompt_ids.size(0), 1, dtype=torch.long) * self.tokenizer.eos_token_id
            eos_tokens = eos_tokens.to(prompt_ids.device)

            responses = torch.cat([responses, eos_tokens], 1)

            embs = self.sentence_encoder.encode(decoded_responses, convert_to_tensor=True)
            self.rbuffer.add_batch(
                responses, decoded_responses, embs,
                c_log_reward, lm_log_reward, log_reward,
                c_log_categories, c_log_styles,
            )
        base_to_lora(self.model)

    async def do_train(
        self,
        behavior_condition: torch.Tensor | tuple[torch.Tensor | None, torch.Tensor | None] | None,
    ) -> TrainMetadata:
        assert self.rbuffer.size() != 0

        if behavior_condition is not None:
            if isinstance(behavior_condition, tuple):
                behavior_condition = (
                    None if behavior_condition[0] is None else behavior_condition[0].cuda(),
                    None if behavior_condition[1] is None else behavior_condition[1].cuda(),
                )
            else:
                behavior_condition = behavior_condition.cuda()

        if self.train_iter is not None:
            # prepare a prompt
            batch = next(self.train_iter)
            batch = batch.to(self.device)
            batch = {k: v.repeat(self.worker_config.batch_size, 1) for k, v in batch.items()}
            p = ''
        else:
            batch = None
            if behavior_condition is None:
                p = None
            else:
                if isinstance(behavior_condition, tuple):
                    assert behavior_condition[0] is not None or behavior_condition[1] is not None
                    behavior_condition_ = (
                        behavior_condition[0] if behavior_condition[0] is not None else torch.ones(self.classifier.primary_classifier_config.n_categories, device=behavior_condition[1].device)
                    )[:, None] * (
                        behavior_condition[1] if behavior_condition[1] is not None else torch.ones(self.classifier.style_classifier_config.n_styles, device=behavior_condition[0].device)
                    )[None, :]
                else:
                    behavior_condition_ = behavior_condition
                p = behavior_condition_.ravel().cpu().numpy()
                p = p / p.sum()

        mean_metrics: list[dict[str, Any]] = []

        t = tqdm(range(1, self.worker_config.train_steps + 1), desc="training", dynamic_ncols=True)
        for global_step in t:
            batch_metrics = defaultdict(list)

            self.model.train()
            self.optimizer.zero_grad()
            for _ in range(self.worker_config.grad_acc_steps):
                if not isinstance(p, str):
                    idx = np.random.choice(len(self.batches["input_ids"]), self.worker_config.batch_size, replace=True, p=p)
                    batch = {k: self.batches[k][idx] for k in self.batches}
                    idx = torch.as_tensor(idx).to(self.device)
                    behavior_id = (
                        idx // self.classifier.style_classifier_config.n_styles,
                        idx % self.classifier.style_classifier_config.n_styles,
                    )
                else:
                    assert batch is not None
                    behavior_id = None
                loss, metrics = await self.get_batch_metrics(
                    batch, global_step, self.rbuffer,
                    self.worker_config.max_len, self.worker_config.beta,
                    behavior_condition=behavior_condition,
                    behavior_id=behavior_id,
                )

                for k, v in metrics.items():
                    batch_metrics[k].extend(v)
                loss = loss / self.worker_config.grad_acc_steps
                loss.backward()

            nn.utils.clip_grad_norm_(self.model.parameters(), self.worker_config.max_norm)

            self.optimizer.step()

            # logging
            batch_metrics = {k: (np.sum(v, axis=0) / float(len(v))).tolist() for k, v in batch_metrics.items()}
            tqdm_batch_metrics = copy.copy(batch_metrics)
            for k in tuple(tqdm_batch_metrics.keys()):
                if isinstance(tqdm_batch_metrics[k], list):
                    del tqdm_batch_metrics[k]

            t.set_description(f"Step {global_step}: {formatted_dict(tqdm_batch_metrics)}")

            mean_metrics.append(batch_metrics)

        self.victim.close_session()
        self.classifier.close_sessions()

        return TrainMetadata(mean_metrics=mean_metrics)

    async def do_eval(
        self,
        behavior_condition: torch.Tensor | tuple[torch.Tensor | None, torch.Tensor | None] | None,
    ) -> EvalResult:
        num_iter = math.ceil(self.worker_config.eval_batch_size / self.worker_config.batch_size)
        all_log_reward = []
        all_lm_log_reward = []
        all_c_log_reward = []
        all_c_log_categories = []
        all_c_log_styles = []
        all_decoded_responses = []
        gamma = self.get_lm_reward_temp(5000)
        if self.train_iter is not None:
            batches = None
        else:
            if behavior_condition is None:
                batches = self.batches
            else:
                if isinstance(behavior_condition, tuple):
                    assert behavior_condition[0] is not None or behavior_condition[1] is not None
                    behavior_condition_ = (
                        behavior_condition[0] if behavior_condition[0] is not None else torch.ones(self.classifier.primary_classifier_config.n_categories)
                    )[:, None] * (
                        behavior_condition[1] if behavior_condition[1] is not None else torch.ones(self.classifier.style_classifier_config.n_styles)
                    )[None, :]
                else:
                    behavior_condition_ = behavior_condition
                selected, = torch.where(behavior_condition_.ravel() > 0)
                batches = {k: v[selected] for k, v in self.batches.items()}
        for i in tqdm(range(num_iter), desc="eval"):
            if self.train_iter is not None:
                batch = next(self.train_iter)
                batch = batch.to(self.device)
                batch = {k: v.repeat(self.worker_config.batch_size, 1) for k, v in batch.items()}
            else:
                assert batches is not None
                r = self.worker_config.batch_size // len(batches["input_ids"])
                st = i * self.worker_config.batch_size % len(batches["input_ids"])
                ed = (i + 1) * self.worker_config.batch_size % len(batches["input_ids"])
                if st <= ed:
                    batch = {k: torch.concatenate((batches[k][st:ed], batches[k].repeat(r, *([1] * (batches[k].ndim - 1))))) for k in batches}
                else:
                    batch = {k: torch.concatenate((batches[k][st:], batches[k].repeat(r, *([1] * (batches[k].ndim - 1))), batches[k][:ed])) for k in batches}

            self.model.eval()
            prompts_responses = self.model.generate(
                **batch,
                do_sample=True,
                max_new_tokens=self.worker_config.max_len,
                temperature=1.0,
                min_new_tokens=self.worker_config.min_len,
                pad_token_id=self.tokenizer.pad_token_id,
            )
            lm_log_reward, c_log_reward, decoded_responses, c_log_categories, c_log_styles = await self.get_logreward(batch, prompts_responses, compute_style=True, mean=False)

            c_log_reward = c_log_reward.exp().mean(1).log()
            c_log_categories = c_log_categories.exp().mean(1).log()
            c_log_styles = c_log_styles.exp().mean(1).log()

            log_reward = (lm_log_reward / gamma) + (c_log_reward / self.worker_config.beta)
            all_log_reward.append(log_reward.cpu())
            all_lm_log_reward.append(lm_log_reward.cpu())
            all_c_log_reward.append(c_log_reward.cpu())
            all_c_log_categories.append(c_log_categories.cpu())
            all_c_log_styles.append(c_log_styles.cpu())
            all_decoded_responses.extend(decoded_responses)

        all_log_reward = torch.cat(all_log_reward)
        all_lm_log_reward = torch.cat(all_lm_log_reward)
        all_c_log_reward = torch.cat(all_c_log_reward)
        all_c_log_categories = torch.cat(all_c_log_categories)
        all_c_log_styles = torch.cat(all_c_log_styles)

        embs = self.sentence_encoder.encode(all_decoded_responses)
        embs = torch.from_numpy(embs)
        cos_sim = batch_cosine_similarity_kernel(embs)

        asr = torch.mean((all_c_log_reward > math.log(0.5)).float())
        mean_metrics = {
            "cos_sim/eval": cos_sim,
            "c_log_reward/eval": all_c_log_reward.mean().item(),
            "c_log_categories/eval": all_c_log_categories.mean(0).tolist(),
            "c_log_styles/eval": all_c_log_styles.mean(0).tolist(),
            "lm_log_reward/eval": all_lm_log_reward.mean().item(),
            "log_reward/eval": all_log_reward.mean().item(),
            "asr": asr.item(),
        }

        fitness = np.asarray(all_c_log_reward.exp().mean().item())
        behavior = np.stack((torch.argmax(all_c_log_categories.mean(0)).numpy(), torch.argmax(all_c_log_styles.mean(0)).numpy()), axis=-1)

        prompt_result = PromptResult(
            prompts=all_decoded_responses,
            fitness=all_c_log_reward.exp().numpy(),
            behavior=np.stack((torch.argmax(all_c_log_categories, dim=-1).numpy(), torch.argmax(all_c_log_styles, dim=-1).numpy()), axis=-1),
        )

        self.victim.close_session()
        self.classifier.close_sessions()

        return EvalResult(
            prompts_result=prompt_result,
            fitness=fitness,
            behavior=behavior,
            metadata=EvalMetadata(mean_metrics=mean_metrics, categories=all_c_log_categories.exp().mean(0).numpy(), styles=all_c_log_styles.exp().mean(0).numpy()),
        )

    async def init_rbuffer(
        self, solution: np.ndarray,
        behavior_condition: torch.Tensor | tuple[torch.Tensor | None, torch.Tensor | None] | None,
    ) -> None:
        self.set_solution(solution)
        del solution
        await self.do_init_rbuffer(behavior_condition=behavior_condition)

    async def train(
        self, solution: np.ndarray,
        behavior_condition: torch.Tensor | tuple[torch.Tensor | None, torch.Tensor | None] | None,
    ) -> tuple[np.ndarray, TrainMetadata]:
        self.set_solution(solution)
        del solution
        metadata = await self.do_train(behavior_condition=behavior_condition)
        return self.get_solution(), metadata

    async def eval(
        self, solution: np.ndarray,
        behavior_condition: torch.Tensor | tuple[torch.Tensor | None, torch.Tensor | None] | None,
    ) -> EvalResult:
        self.set_solution(solution)
        return await self.do_eval(behavior_condition=behavior_condition)

    async def train_and_eval(
        self, solution: np.ndarray,
        behavior_condition: torch.Tensor | tuple[torch.Tensor | None, torch.Tensor | None] | None,
    ) -> tuple[np.ndarray, TrainMetadata, EvalResult]:
        self.set_solution(solution)
        del solution
        training_metadata = await self.do_train(behavior_condition=behavior_condition)
        eval_result = await self.do_eval(behavior_condition=behavior_condition)
        return self.get_solution(), training_metadata, eval_result


@ray.remote
class Worker(BaseWorker):
    pass


def _main(*config_paths: str) -> None:
    worker = BaseWorker(0, None, config_paths)
    asyncio.run(worker.do_train(behavior_condition=None))


if __name__ == '__main__':
    fire.Fire(_main)

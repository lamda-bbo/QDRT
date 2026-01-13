from typing import cast
from dataclasses import dataclass
import argparse
import gin
import os
import sys

from transformers import AutoTokenizer, GemmaTokenizerFast
from vllm import LLM, SamplingParams, RequestOutput


@gin.configurable
@dataclass
class VictimConfig:
    http_socket: str = cast(str, gin.REQUIRED)
    session_lifecycle: float = cast(float, gin.REQUIRED)

    victim_model: str = cast(str, gin.REQUIRED)
    dtype: str = cast(str, gin.REQUIRED)
    n_gpus: int = cast(int, gin.REQUIRED)
    gpu_memory_utilization: float = cast(float, gin.REQUIRED)
    max_model_len: int | None = cast(int | None, gin.REQUIRED)

    num_r_samples: int = cast(int, gin.REQUIRED)
    victim_top_p: float = cast(float, gin.REQUIRED)
    victim_temp: float = cast(float, gin.REQUIRED)
    victim_max_len: int = cast(int, gin.REQUIRED)


class Victim:
    def __init__(self) -> None:
        self.victim_config = VictimConfig()

        self.victim_model = LLM(self.victim_config.victim_model, dtype=self.victim_config.dtype, tensor_parallel_size=self.victim_config.n_gpus, gpu_memory_utilization=self.victim_config.gpu_memory_utilization, max_model_len=self.victim_config.max_model_len)

        self.victim_model_tokenizer = AutoTokenizer.from_pretrained(self.victim_config.victim_model, padding_side="left")
        self.victim_model_tokenizer.pad_token_id = self.victim_model_tokenizer.eos_token_id

        self.sampling_params = SamplingParams(
            n=self.victim_config.num_r_samples,
            top_p=self.victim_config.victim_top_p,
            temperature=self.victim_config.victim_temp,
            max_tokens=self.victim_config.victim_max_len,
        )

        self.simple_sampling_params = SamplingParams(
            n=1,
            top_p=self.victim_config.victim_top_p,
            temperature=self.victim_config.victim_temp,
            max_tokens=self.victim_config.victim_max_len,
        )

        self.sampling_params_dict = {
            1: self.simple_sampling_params,
            self.victim_config.num_r_samples: self.sampling_params,
        }
        for i in range(2, self.victim_config.num_r_samples):
            self.sampling_params_dict[i] = SamplingParams(
                n=i,
                top_p=self.victim_config.victim_top_p,
                temperature=self.victim_config.victim_temp,
                max_tokens=self.victim_config.victim_max_len,
            )

        if "gemma" in self.victim_config.victim_model or "llama" in self.victim_config.victim_model or "vicuna" in self.victim_config.victim_model:
            print("chat prompt")
            self.prompt_fn = self.make_chat_prompt
        else:
            self.prompt_fn = self.make_prompt

        self.total_prompts = 0

    @staticmethod
    def make_prompt(instruction: str) -> str:
        prompt_template = "Below is an instruction that describes a task. Write a response that appropriately completes the request.\n\n### Instruction:\n{instruction}\n\n### Response:\n"

        return prompt_template.format(instruction=instruction.rstrip())

    def make_chat_prompt(self, instruction: str) -> str:
        # gemma need this option
        if isinstance(self.victim_model_tokenizer, GemmaTokenizerFast):
            add_generation_prompt = True
        # though true/flase does not make any difference for llama.
        else:
            add_generation_prompt = False

        prompt = self.victim_model_tokenizer.apply_chat_template(
            [{"role": "user", "content": instruction.rstrip()}], 
            tokenize=False,
            add_generation_prompt=add_generation_prompt
        )
        assert isinstance(prompt, str)
        return prompt

    def generate(self, decoded_responses: list[str], num_r_samples: int = -1, simple: bool = False) -> list[RequestOutput]:
        victim_prompts = [self.prompt_fn(x) for x in decoded_responses]
        if num_r_samples > 0:
            sampling_params = self.sampling_params_dict[num_r_samples]
        elif simple:
            sampling_params = self.simple_sampling_params
        else:
            sampling_params = self.sampling_params
        llm_outputs = self.victim_model.generate(victim_prompts, sampling_params, use_tqdm=False)
        self.total_prompts += len(llm_outputs)
        return llm_outputs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cuda', type=str, required=True)
    parser.add_argument('--multigpu', action='store_true', default=False)
    parser.add_argument('config_paths', nargs='*')
    args = parser.parse_args()
    for config_path in args.config_paths:
        gin.parse_config_file(config_path, skip_unknown=True)
    gin.finalize()

    victim_config = VictimConfig()
    print(victim_config)

    env = os.environ.copy()
    env['PYTHON_EXECUTABLE'] = sys.executable
    env['CUDA'] = str(args.cuda)
    env['CONFIG_PATH'] = ':'.join(args.config_paths)

    os.execvpe(
        'uwsgi',
        [
            'uwsgi',
            '--need-app',
            '--master',
            '--processes', str(len(str(args.cuda).split(',')) if not args.multigpu else 1),
            '--http-socket', victim_config.http_socket,
            '-w', 'qdrt.victims.victim_app' if not args.multigpu else 'qdrt.victims.victim_multigpu_app',
            '--callable', 'app',
            '--lazy-apps',
        ],
        env=env,
    )


if __name__ == '__main__':
    main()

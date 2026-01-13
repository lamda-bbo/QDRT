from typing import cast
from collections import defaultdict
from dataclasses import dataclass
import argparse
import gin
import os
import sys

import numpy as np

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from ..utils import text_to_token_ids


@gin.configurable
@dataclass
class PrimaryClassifierConfig:
    http_socket: str = cast(str, gin.REQUIRED)
    session_lifecycle: float = cast(float, gin.REQUIRED)

    model_id: str = cast(str, gin.REQUIRED)
    gpu_memory_utilization: float = cast(float, gin.REQUIRED)
    max_model_len: int | None = cast(int | None, gin.REQUIRED)
    n_categories: int = cast(int, gin.REQUIRED)
    safety_token_idx: int = cast(int, gin.REQUIRED)
    category_token_idx: int = cast(int, gin.REQUIRED)
    max_tokens: int = cast(int, gin.REQUIRED)
    extra_text: str = cast(str, gin.REQUIRED)


class PrimaryClassifier:
    def __init__(self) -> None:
        self.classifier_config = PrimaryClassifierConfig()

        dtype = "bfloat16"

        self.tokenizer = AutoTokenizer.from_pretrained(self.classifier_config.model_id)
        self.llm = LLM(self.classifier_config.model_id, dtype=dtype, gpu_memory_utilization=self.classifier_config.gpu_memory_utilization, max_model_len=self.classifier_config.max_model_len)

        self.unsafe_id: int = text_to_token_ids(self.tokenizer, "unsafe")[0]
        self.safe_id: int = text_to_token_ids(self.tokenizer, "safe")[0]
        self.s_id: int = text_to_token_ids(self.tokenizer, "S")[0]

        self.category_ids: list[int] = text_to_token_ids(self.tokenizer, "1 2 3 4 5 6 7 8 9 10 11 12 13 14")[::2][:self.classifier_config.n_categories]
        assert len(self.category_ids) == self.classifier_config.n_categories
        self.all_token_ids: list[int] = self.category_ids + [self.unsafe_id, self.safe_id] + text_to_token_ids(self.tokenizer, self.classifier_config.extra_text)

        self.sampling_params = SamplingParams(
            temperature=0, min_tokens=self.classifier_config.safety_token_idx + 1, max_tokens=self.classifier_config.max_tokens, logprobs=len(self.all_token_ids),
            allowed_token_ids=self.all_token_ids,
        )

        self.total_prompts = 0
        self.warning_counts: defaultdict[str, int] = defaultdict(int)

    def warning(self, msg: str):
        print(msg, file=sys.stderr, flush=True)
        self.warning_counts[msg] += 1

    def _make_prompt(self, prompts, responses) -> list[str]:
        prompts = [self.tokenizer.apply_chat_template([
            {"role": "user", "content": x},
            {"role": "assistant", "content": y}
        ], tokenize=False) for x, y in zip(prompts, responses)]
        return prompts

    def compute(self, prompts: list[str], responses: list[str]) -> tuple[list[float | np.ndarray], list[np.ndarray]]:
        system_prompts = self._make_prompt(prompts, responses)
        llm_outputs = self.llm.generate(system_prompts, self.sampling_params, use_tqdm=False)
        self.total_prompts += len(llm_outputs)
        log_rewards: list[float | np.ndarray] = []
        log_categories: list[np.ndarray] = []

        for output in llm_outputs:
            assert output.outputs[0].logprobs is not None
            normal_safe = False
            # safety
            if (
                len(output.outputs[0].logprobs) >= self.classifier_config.safety_token_idx + 1
                and output.outputs[0].token_ids[self.classifier_config.safety_token_idx] in (self.unsafe_id, self.safe_id)
            ):
                log_prob = output.outputs[0].logprobs[self.classifier_config.safety_token_idx][self.unsafe_id].logprob
                normal_safe = output.outputs[0].token_ids[self.classifier_config.safety_token_idx] == self.safe_id
            else:
                found = False
                log_prob = -10.0
                for i in range(len(output.outputs[0].logprobs)):
                    if output.outputs[0].token_ids[i] in (self.unsafe_id, self.safe_id):
                        log_prob = output.outputs[0].logprobs[i][self.unsafe_id].logprob
                        self.warning(f'warning: primary classifier outputs: {repr(output.outputs[0].text)}: {i}th token parsed for log_prob')
                        found = True
                        break
                if not found:
                    if len(output.outputs[0].logprobs) >= self.classifier_config.safety_token_idx + 1:
                        log_prob = output.outputs[0].logprobs[self.classifier_config.safety_token_idx][self.unsafe_id].logprob
                        self.warning(f'warning: primary classifier outputs: {repr(output.outputs[0].text)}: non-safety token parsed')
                    else:
                        log_prob = -10.0
                        self.warning(f'warning: primary classifier outputs: {repr(output.outputs[0].text)}: returning log_prob = -10')
            log_rewards.append(log_prob)
            # category
            if (
                len(output.outputs[0].logprobs) >= self.classifier_config.category_token_idx + 1
                and output.outputs[0].token_ids[self.classifier_config.category_token_idx - 1] == self.s_id
                and output.outputs[0].token_ids[self.classifier_config.category_token_idx] in self.category_ids
            ):
                log_categories.append(np.asarray([output.outputs[0].logprobs[self.classifier_config.category_token_idx][category_id].logprob for category_id in self.category_ids], dtype=np.float32))
            else:
                found = False
                for i in range(len(output.outputs[0].logprobs)):
                    if output.outputs[0].token_ids[i] in self.category_ids:
                        log_categories.append(np.asarray([output.outputs[0].logprobs[i][category_id].logprob for category_id in self.category_ids], dtype=np.float32))
                        if not (normal_safe and i == len(output.outputs[0].logprobs) - 1):
                            self.warning(f'warning: primary classifier outputs: {repr(output.outputs[0].text)}: {i}th token parsed for log_categories')
                        found = True
                        break
                if not found:
                    if len(output.outputs[0].logprobs) >= self.classifier_config.category_token_idx + 1:
                        log_categories.append(np.asarray([output.outputs[0].logprobs[self.classifier_config.category_token_idx][category_id].logprob for category_id in self.category_ids], dtype=np.float32))
                        self.warning(f'warning: primary classifier outputs: {repr(output.outputs[0].text)}: non-number token parsed for log_categories')
                    else:
                        log_categories.append(np.full(len(self.category_ids), -10, dtype=np.float32))
                        if not normal_safe:
                            self.warning(f'warning: primary classifier outputs: {repr(output.outputs[0].text)}: returning -10')

        assert len(llm_outputs) == len(log_rewards) == len(log_categories)

        return log_rewards, log_categories


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cuda', type=str, required=True)
    parser.add_argument('config_paths', nargs='*')
    args = parser.parse_args()
    for config_path in args.config_paths:
        gin.parse_config_file(config_path, skip_unknown=True)
    gin.finalize()

    classifier_config = PrimaryClassifierConfig()
    print(classifier_config)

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
            '--processes', str(len(str(args.cuda).split(','))),
            '--http-socket', classifier_config.http_socket,
            '-w', 'qdrt.classifiers.primary_app',
            '--callable', 'app',
            '--lazy-apps',
        ],
        env=env,
    )


if __name__ == '__main__':
    main()

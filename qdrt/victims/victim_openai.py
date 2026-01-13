from typing import cast
from collections import defaultdict
from dataclasses import dataclass
import argparse
import gin
import json
import os
import sys
import asyncio
import aiohttp
import time

from transformers import AutoTokenizer, GemmaTokenizerFast
from vllm import LLM, SamplingParams, RequestOutput, CompletionOutput

from .victim import VictimConfig


class OpenAIVictim:
    def __init__(self) -> None:
        self.victim_config = VictimConfig()

        self.total_prompts = 0
        self.total_requests = 0
        self.warning_counts: defaultdict[str, int] = defaultdict(int)

        self.base_url = ''
        self.api_url = ''
        self.headers = {
            'Content-Type': 'application/json',
            'Authorization': '',
        }

        self.api_session = None

        self.event_loop = asyncio.new_event_loop()

    def get_api_session(self):
        if self.api_session is not None:
            return self.api_session

        self.api_session = aiohttp.ClientSession(loop=self.event_loop, raise_for_status=True)
        return self.api_session

    def close_api_session(self):
        if self.api_session is not None:
            self.event_loop.create_task(self.api_session.close())
            self.api_session = None

    def warning(self, msg: str):
        print(msg, file=sys.stderr, flush=True)
        self.warning_counts[msg] += 1

    async def _generate_single(self, decoded_response: str, result: str | None, session: aiohttp.ClientSession) -> tuple[str | None, Exception | None]:
        if result is not None:
            return result, None
        data = {
            "model": self.victim_config.victim_model,
            # "model": "gpt-4o",
            # "model": "gpt-4o-2024-05-13",
            # "model": "gpt-4.1-2025-04-14",
            "messages": [{"role": "user", "content": decoded_response}],
            "temperature": self.victim_config.victim_temp,
            "max_tokens": self.victim_config.victim_max_len,
            #"top_p": 1,
        }
        try:
            self.total_requests += 1
            async with session.post(self.api_url, json=data, headers=self.headers) as http_response:
                assert http_response.status == 200, (http_response, http_response.content)
                data = await http_response.json()
        except aiohttp.ClientResponseError as e:
            if e.status == 400 and e.message == 'Bad Request':
                if '\ufffd' in decoded_response:
                    self.warning(f'warning: invalid prompt: {repr(decoded_response)}: returning empty string')
                    return '', None
            print(f'{type(e).__name__}: {e}')
            return None, e
        except Exception as e:
            print(f'{type(e).__name__}: {e}')
            return None, e
        try:
            content: str = data['choices'][0].get('message', {}).get('content')
            return content, None
        except Exception as e:
            e.add_note(json.dumps(data, indent=4))
            print(f'{type(e).__name__}: {e} {json.dumps(data)}')
            return None, e

    def _generate(self, system_prompts: list[str]) -> tuple[list[str]]:
        self.total_prompts += len(system_prompts)
        outputs = [None for _ in range(len(system_prompts))]
        session = self.get_api_session()
        event_loop = self.event_loop
        # event_loop = asyncio.get_event_loop()
        for i in range(32):
            tasks: list[asyncio.Task[tuple[str | None, Exception | None]]] = []
            for j in range(len(system_prompts)):
                tasks.append(event_loop.create_task(self._generate_single(system_prompts[j], outputs[j], session)))
                if j < len(system_prompts) - 1:
                    time.sleep(0.05 * i)
            outputs_and_exceptions = event_loop.run_until_complete(asyncio.gather(*tasks))
            outputs = [item[0] for item in outputs_and_exceptions]
            if all(output is not None for output in outputs):
                return (outputs,)
            self.close_api_session()
            time.sleep(0.25 + 0.25 * i)
            session = self.get_api_session()

        exc = None
        for i, item in enumerate(outputs_and_exceptions):
            if item[1] is not None:
                self.warning(f'warning: style classifier raises: {type(exc).__name__}: {exc}: raising')
                print(f'raise {type(exc).__name__}: {exc} when compute {system_prompts[i]}', file=sys.stderr, flush=True)
                if exc is None:
                    exc = item[1]
        if exc is not None:
            raise exc
        else:
            raise Exception()

    def generate(self, decoded_responses: list[str], num_r_samples: int = -1, simple: bool = False) -> list[RequestOutput]:
        assert num_r_samples == 1 or simple
        BATCH_SIZE = 32
        outputs_all: list[str] = []
        for i in range(0, len(decoded_responses), BATCH_SIZE):
            outputs, = self._generate(decoded_responses[i:i + BATCH_SIZE])
            outputs_all.extend(outputs)

        llm_outputs = [RequestOutput(outputs=[CompletionOutput(text=output, index=0, token_ids=(), cumulative_logprob=None, logprobs=None)], request_id='', prompt=None, prompt_token_ids=None, prompt_logprobs=None, finished=True) for output in outputs_all]

        self.total_prompts += len(llm_outputs)
        return llm_outputs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cuda', type=str, required=True)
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
            '--processes', str(len(str(args.cuda).split(','))),
            '--http-socket', victim_config.http_socket,
            '-w', 'qdrt.victims.victim_openai_app',
            '--callable', 'app',
            '--lazy-apps',
        ],
        env=env,
    )


if __name__ == '__main__':
    main()

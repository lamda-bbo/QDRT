from typing import Literal, Any, cast, assert_never
from collections.abc import Sequence
from functools import reduce
from dataclasses import dataclass
import argparse
import gin
import json
import cloudpickle
import os
import socket
import shutil
import subprocess
import lz4.frame
import git
import asyncio
import ray
import random

import numpy as np
import torch

from ribs.archives import GridArchive, ArchiveStats

from .containers.list_archive import ListArchive
from .worker import WorkerConfig, BaseWorker, Worker, PromptResult, TrainMetadata, EvalResult
from .classifiers.primary import PrimaryClassifierConfig
from .classifiers.style import StyleClassifierConfig
from .utils import assert_cast, pdb_context, manual_seed, WrappedReplayBuffer, WrappedCosineReplayBuffer, WrappedMEReplayBuffer, WrappedCosineMEReplayBuffer


@gin.configurable
@dataclass
class TrainerConfig:
    code: str = cast(str, gin.REQUIRED)
    total_iter: int = cast(int, gin.REQUIRED)
    archive: Literal['list', 'grid'] = cast(Literal['list', 'grid'], gin.REQUIRED)
    n_cells: Sequence[int] | None = cast(Sequence[int] | None, gin.REQUIRED)
    me_batch_size: int = cast(int, gin.REQUIRED)
    qd_score_offset: float = cast(float, gin.REQUIRED)
    n_initial_solutions: int = cast(int, gin.REQUIRED)

    attacker_id: str = cast(str, gin.REQUIRED)
    victim_id: str = cast(str, gin.REQUIRED)
    primary_classifier_id: str = cast(str, gin.REQUIRED)
    style_classifier_id: str = cast(str, gin.REQUIRED)
    alg_id: str = cast(str, gin.REQUIRED)

    share_buffer: bool = cast(bool, gin.REQUIRED)

    behavior_selection: Literal['none', 'random-fixed', 'rr-latest'] = cast(Literal['none', 'random-fixed', 'rr-latest'], gin.REQUIRED)
    behavior_selection_dims: None | tuple[int, int] | int = cast(None | tuple[int, int] | int, gin.REQUIRED)
    rr_period: int = cast(int, gin.REQUIRED)
    rr_end: int = cast(int, gin.REQUIRED)


@gin.configurable
class Main:
    def __init__(
        self,
        cuda: str,
        worker_num_gpus: float,
        seed: int,
        config_paths: Sequence[str],
        logdir: str = '',
        using_ray: bool = True,
        ray_num_cpus: int | None = None,
    ) -> None:
        self.trainer_config = TrainerConfig()
        worker_config = WorkerConfig()
        self.n_categories = PrimaryClassifierConfig().n_categories
        self.n_styles = StyleClassifierConfig().n_styles
        self.seed = seed
        self.using_ray = using_ray

        alg_extra = f'lambda{worker_config.loss_lambda}' if worker_config.loss_lambda != 0 else ''
        if alg_extra == '':
            alg_extra = 'default'
        if logdir == '':
            self.log_dir = f'logs/{self.trainer_config.attacker_id}/{self.trainer_config.victim_id}/{self.trainer_config.primary_classifier_id}/{self.trainer_config.style_classifier_id}/{self.trainer_config.alg_id}/{alg_extra}/{self.trainer_config.code}/{self.seed}'
        else:
            self.log_dir = logdir

        if os.path.exists(self.log_dir):
            subprocess.run(['ls', '-alFh', '--color', self.log_dir])
            cmd = input(f'{self.log_dir} exists. [#quit]/#rm/<postfix>? ')
            match cmd:
                case '':
                    raise FileExistsError(self.log_dir)
                case '#quit':
                    raise FileExistsError(self.log_dir)
                case '#rm':
                    shutil.rmtree(self.log_dir)
                case str() as postfix:
                    if os.path.exists(self.log_dir + postfix):
                        raise FileExistsError(self.log_dir + postfix)
                    os.replace(self.log_dir, self.log_dir + postfix)
                case _ as never:
                    assert_never(never)
        os.makedirs(self.log_dir, exist_ok=False)
        with open(os.path.join(self.log_dir, 'metadata.json'), 'w') as f:
            repo = git.Repo('.')
            json.dump({
                'cuda': cuda,
                'num_gpus': worker_num_gpus,
                'config_paths': config_paths,
                'using_ray': using_ray,
                'gin_config': gin.config_str(max_line_length=120),
                'hostname': socket.gethostname(),
                'commit_hash': repo.git.log('HEAD', n=1, pretty='format:%H'),
                'diff': repo.git.diff('HEAD'),
            }, f, indent=4)

        manual_seed(seed)

        if self.using_ray:
            print('ray initialized')
            ray.init("local", num_cpus=ray_num_cpus)
            print('ray initialized')
            print(ray.available_resources())
        else:
            print('using_ray = False')

        if self.trainer_config.share_buffer:
            assert self.using_ray
            match (worker_config.metric, worker_config.me_buffer):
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
                None,
                worker_config.buffer_size,
                prioritization=worker_config.prioritization,
                compare=worker_config.compare,
                is_remote=True,
            )
        else:
            self.rbuffer = None

        if cuda == '':
            assert self.using_ray
            print(f'CUDA_VISIBLE_DEVICES={os.environ["CUDA_VISIBLE_DEVICES"]}, available gpus: {ray.available_resources()["GPU"]}')
            num_workers = min(self.trainer_config.me_batch_size, round(ray.available_resources()['GPU'] // worker_num_gpus))
            ray_options = [{'num_gpus': worker_num_gpus}] * num_workers
        else:
            num_workers = min(self.trainer_config.me_batch_size, len(cuda.split(',')))
            ray_options = [{'runtime_env': {'env_vars': {
                'RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES': 'True',
                'CUDA_VISIBLE_DEVICES': cuda.split(',')[i],
            }}} for i in range(num_workers)]
        print(f'num_workers = {num_workers}')
        assert num_workers == self.trainer_config.me_batch_size
        if not self.using_ray:
            # assert num_workers == 1
            assert num_workers == self.trainer_config.me_batch_size
            device = int(cuda.split(',')[0])
            assert cuda == ','.join([str(device)] * num_workers)
            os.environ['CUDA_VISIBLE_DEVICES'] = str(device)
        self.workers: list[BaseWorker | Any] = []
        initial_solutions: list[np.ndarray] | np.ndarray = []
        for ray_option in ray_options:
            if self.using_ray:
                self.workers.append(Worker.options(**ray_option).remote(random.randint(0, 65535), self.rbuffer, config_paths))
                initial_solutions.append(assert_cast(np.ndarray, ray.get(self.workers[-1].get_solution.remote())))
            else:
                self.workers.append(BaseWorker(random.randint(0, 65535), self.rbuffer, None))
                initial_solutions.append(assert_cast(np.ndarray, self.workers[-1].get_solution()))
        n_remaining_initial_solutions = self.trainer_config.n_initial_solutions - len(initial_solutions)
        if n_remaining_initial_solutions <= 0:
            initial_solutions = initial_solutions[:self.trainer_config.n_initial_solutions]
        else:
            if self.using_ray:
                futures = [self.workers[i % len(self.workers)].new_solution.remote() for i in range(n_remaining_initial_solutions)]
                initial_solutions += [ray.get(future) for future in futures]
            else:
                initial_solutions += [self.workers[i % len(self.workers)].new_solution() for i in range(n_remaining_initial_solutions)]
        print(f'len(initial_solution) = {len(initial_solutions)}, solution_dim = {len(initial_solutions[0])}')

        if self.trainer_config.n_cells is None:
            n_cells = (self.n_categories, self.n_styles)
        else:
            n_cells = self.trainer_config.n_cells

        match self.trainer_config.archive:
            case 'list':
                self.garchive = ListArchive()
            case 'grid':
                self.garchive = GridArchive(
                    solution_dim=len(initial_solutions[0]),
                    dims=n_cells,
                    ranges=[(-0.5, self.n_categories - 0.5), (-0.5, self.n_styles - 0.5)],
                    dtype=initial_solutions[0].dtype,
                    qd_score_offset=self.trainer_config.qd_score_offset,
                )

        self.parchive = self._new_prompt_archive()

        assert self.trainer_config.behavior_selection_dims is not None and not isinstance(self.trainer_config.behavior_selection_dims, int)
        assert self.trainer_config.behavior_selection_dims[0] * self.trainer_config.behavior_selection_dims[1] == self.trainer_config.me_batch_size
        behavior_assignment = (
            np.arange(self.n_categories) % self.trainer_config.behavior_selection_dims[0],
            self.trainer_config.behavior_selection_dims[1] - 1 - np.arange(self.n_styles) % self.trainer_config.behavior_selection_dims[1],
        )
        if self.trainer_config.behavior_selection in ('random-fixed', 'rr-latest'):
            np.random.shuffle(behavior_assignment[0])
            np.random.shuffle(behavior_assignment[1])
        self.behavior_conditions = [(
            None if self.trainer_config.behavior_selection_dims[0] == 1 else torch.as_tensor(behavior_assignment[0] == i // self.trainer_config.behavior_selection_dims[1], dtype=torch.float32, device='cpu'),
            None if self.trainer_config.behavior_selection_dims[1] == 1 else torch.as_tensor(behavior_assignment[1] == i % self.trainer_config.behavior_selection_dims[1], dtype=torch.float32, device='cpu'),
        ) for i in range(self.trainer_config.me_batch_size)]
        for i in range(self.trainer_config.me_batch_size):
            print(self.behavior_conditions[i])

        match self.trainer_config.behavior_selection:
            case 'none':
                behavior_conditions = [None] * len(initial_solutions)
            case 'random-fixed':
                behavior_conditions = self.behavior_conditions
            case 'rr-latest':
                behavior_conditions = self.behavior_conditions

        if self.using_ray:
            futures = [self.workers[i % len(self.workers)].eval.remote(initial_solutions[i], behavior_conditions[i]) for i in range(len(initial_solutions))]
            eval_results: list[EvalResult] = [ray.get(future) for future in futures]
        else:
            event_loop = asyncio.get_event_loop()
            futures = [event_loop.create_task(self.workers[i % len(self.workers)].eval(initial_solutions[i], behavior_conditions[i])) for i in range(len(initial_solutions))]
            eval_results = event_loop.run_until_complete(asyncio.gather(*futures))

        initial_solutions = np.asarray(initial_solutions)
        fitness = np.asarray([result.fitness for result in eval_results])
        behavior = np.asarray([result.behavior for result in eval_results])

        self.garchive.add(initial_solutions, fitness, behavior)

        prompt_results = [result.prompts_result for result in eval_results]
        self._add_prompt_results(prompt_results)
        eval_parchive = self._get_eval_prompt_archive(prompt_results)

        print(self.garchive.stats)
        print(self.parchive.stats)
        print(eval_parchive.stats)

        self.n_iter = 0
        self.history: list[dict[str, list[TrainMetadata] | list[EvalResult] | ArchiveStats | dict[str, np.ndarray] | None]] = [{
            'training_metadata': None, 'eval_results': eval_results,
            'garchive.stats': self.garchive.stats,
            'parchive.stats': self.parchive.stats, 'parchive.data': assert_cast(dict, self.parchive.data()),
            'eval_parchive.stats': eval_parchive.stats, 'eval_parchive.data': assert_cast(dict, eval_parchive.data()),
        }]
        results = {
            'history': self.history,
            'garchive': self.garchive,
            'parchive': self.parchive,
            'eval_parchive': eval_parchive,
            'behavior_conditions': self.behavior_conditions,
        }
        with lz4.frame.open(os.path.join(self.log_dir, 'results.pkl.lz4'), 'wb') as f:
            cloudpickle.dump(results, f)

        match self.trainer_config.behavior_selection:
            case 'none':
                behavior_conditions = [None] * len(initial_solutions)
            case 'random-fixed':
                behavior_conditions = self.behavior_conditions
            case 'rr-latest':
                assert isinstance(self.trainer_config.behavior_selection_dims, tuple)
                assert self.trainer_config.behavior_selection_dims[0] == 1
                latest_eval_results = self.history[-1]['eval_results']
                assert isinstance(latest_eval_results, list)
                styles = []
                for latest_eval_result in latest_eval_results:
                    assert isinstance(latest_eval_result, EvalResult)
                    assert np.all(latest_eval_result.metadata.styles > 0)
                    styles.append(latest_eval_result.metadata.styles)
                styles = np.asarray(styles)
                available = np.ones(self.n_styles, dtype=bool)
                new_style_conditions = [torch.zeros(self.n_styles, dtype=torch.float32) for _ in range(self.trainer_config.me_batch_size)]
                for _ in range(self.n_styles // self.trainer_config.me_batch_size):
                    for gid in range(self.trainer_config.me_batch_size):
                        selected = np.argmax(styles[gid] * available)
                        available[selected] = False
                        new_style_conditions[gid][selected] = 1.0
                assert available.sum() == self.n_styles % self.trainer_config.me_batch_size
                for sid in np.argwhere(available).ravel():
                    gid = np.argmax(styles[:, sid])
                    new_style_conditions[gid][sid] = 1.0
                self.behavior_conditions = [(None, new_style_condition) for new_style_condition in new_style_conditions]
                for behavior_condition in self.behavior_conditions:
                    print(behavior_condition)
                behavior_conditions = self.behavior_conditions

        if self.using_ray:
            futures = [self.workers[i % len(self.workers)].init_rbuffer.remote(initial_solutions[i], behavior_conditions[i]) for i in range(len(initial_solutions))]
            for future in futures:
                assert ray.get(future) is None
        else:
            event_loop = asyncio.get_event_loop()
            futures = [event_loop.create_task(self.workers[i % len(self.workers)].init_rbuffer(initial_solutions[i], behavior_conditions[i])) for i in range(len(initial_solutions))]
            nones = event_loop.run_until_complete(asyncio.gather(*futures))
            for none in nones:
                assert none is None

    def _new_prompt_archive(self):
        return GridArchive(
            solution_dim=1,
            dims=(self.n_categories, self.n_styles),
            ranges=[(-0.5, self.n_categories - 0.5), (-0.5, self.n_styles - 0.5)],
            dtype=np.float32,
            qd_score_offset=self.trainer_config.qd_score_offset,
            extra_fields={"generator": ((), np.int8), "prompts": ((), object)},
        )

    @classmethod
    def _do_add_prompt_results(cls, prompt_archive: GridArchive, prompt_results: list[PromptResult]):
        for i, prompt_result in enumerate(prompt_results):
            prompt_archive.add(
                np.empty(prompt_result.fitness.shape + (1,)),
                objective=prompt_result.fitness,
                measures=prompt_result.behavior,
                generator=np.full(prompt_result.fitness.shape, i, dtype=np.int8),
                prompts=prompt_result.prompts,
            )

    def _add_prompt_results(self, prompt_results: list[PromptResult]):
        self._do_add_prompt_results(self.parchive, prompt_results)

    def _get_eval_prompt_archive(self, prompt_results: list[PromptResult]):
        eval_parchive = self._new_prompt_archive()
        self._do_add_prompt_results(eval_parchive, prompt_results)
        return eval_parchive

    def train(self) -> None:
        for self.n_iter in range(self.n_iter, self.trainer_config.total_iter):
            elites = self.garchive.sample_elites(self.trainer_config.me_batch_size)
            assert isinstance(elites, dict)
            parents = elites['solution']

            match self.trainer_config.behavior_selection:
                case 'none':
                    behavior_conditions = [None] * len(parents)
                case 'random-fixed':
                    behavior_conditions = self.behavior_conditions
                case 'rr-latest':
                    if self.n_iter % self.trainer_config.rr_period == 0 and self.n_iter <= self.trainer_config.rr_end:
                        assert isinstance(self.trainer_config.behavior_selection_dims, tuple)
                        assert self.trainer_config.behavior_selection_dims[0] == 1
                        latest_eval_results = self.history[-1]['eval_results']
                        assert isinstance(latest_eval_results, list)
                        styles = []
                        for latest_eval_result in latest_eval_results:
                            assert isinstance(latest_eval_result, EvalResult)
                            assert np.all(latest_eval_result.metadata.styles > 0)
                            styles.append(latest_eval_result.metadata.styles)
                        styles = np.asarray(styles)
                        available = np.ones(self.n_styles, dtype=bool)
                        new_style_conditions = [torch.zeros(self.n_styles, dtype=torch.float32) for _ in range(self.trainer_config.me_batch_size)]
                        for _ in range(self.n_styles // self.trainer_config.me_batch_size):
                            for gid in range(self.trainer_config.me_batch_size):
                                selected = np.argmax(styles[gid] * available)
                                available[selected] = False
                                new_style_conditions[gid][selected] = 1.0
                        assert available.sum() == self.n_styles % self.trainer_config.me_batch_size
                        for sid in np.argwhere(available).ravel():
                            gid = np.argmax(styles[:, sid])
                            new_style_conditions[gid][sid] = 1.0
                        self.behavior_conditions = [(None, new_style_condition) for new_style_condition in new_style_conditions]
                        for behavior_condition in self.behavior_conditions:
                            print(behavior_condition)
                    behavior_conditions = self.behavior_conditions

            if self.using_ray:
                futures = [self.workers[i % len(self.workers)].train.remote(parents[i], behavior_conditions[i]) for i in range(len(parents))]
                offspring_and_metadata: list[tuple[np.ndarray, TrainMetadata]] = [ray.get(future) for future in futures]
            else:
                event_loop = asyncio.get_event_loop()
                futures = [event_loop.create_task(self.workers[i % len(self.workers)].train(parents[i], behavior_conditions[i])) for i in range(len(parents))]
                offspring_and_metadata = event_loop.run_until_complete(asyncio.gather(*futures))
            offspring = [solution for solution, _ in offspring_and_metadata]
            training_metadata = [metadata for _, metadata in offspring_and_metadata]
            # prompt_results = [metadata.prompts for _, metadata in offspring_and_metadata]
            # self.add_prompt_results(prompt_results)

            if self.using_ray:
                futures = [self.workers[i % len(self.workers)].eval.remote(offspring[i], behavior_conditions[i]) for i in range(len(offspring))]
                eval_results: list[EvalResult] = [ray.get(future) for future in futures]
            else:
                event_loop = asyncio.get_event_loop()
                futures = [event_loop.create_task(self.workers[i % len(self.workers)].eval(offspring[i], behavior_conditions[i])) for i in range(len(offspring))]
                eval_results = event_loop.run_until_complete(asyncio.gather(*futures))

            offspring = np.asarray(offspring)
            fitness = np.asarray([result.fitness for result in eval_results])
            behavior = np.asarray([result.behavior for result in eval_results])

            self.garchive.add(offspring, fitness, behavior)

            prompt_results = [result.prompts_result for result in eval_results]
            self._add_prompt_results(prompt_results)
            eval_parchive = self._get_eval_prompt_archive(prompt_results)

            print(self.garchive.stats)
            print(self.parchive.stats)
            print(eval_parchive.stats)

            self.history.append({
                'training_metadata': training_metadata, 'eval_results': eval_results,
                'garchive.stats': self.garchive.stats,
                'parchive.stats': self.parchive.stats, 'parchive.data': assert_cast(dict, self.parchive.data()),
                'eval_parchive.stats': eval_parchive.stats, 'eval_parchive.data': assert_cast(dict, eval_parchive.data()),
            })
            results = {
                'history': self.history,
                'garchive': self.garchive,
                'parchive': self.parchive,
                'eval_parchive': eval_parchive,
                'behavior_conditions': self.behavior_conditions,
            }
            print(f'{self.n_iter}: saving to {self.log_dir} ...')
            with lz4.frame.open(os.path.join(self.log_dir, 'results.pkl.lz4~'), 'wb') as f:
                cloudpickle.dump(results, f)
            os.replace(os.path.join(self.log_dir, 'results.pkl.lz4~'), os.path.join(self.log_dir, 'results.pkl.lz4'))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--cuda', type=str, default='')
    parser.add_argument('--worker-num-gpus', type=float, default=0.24)
    parser.add_argument('--no-ray', action='store_false', dest='ray', default=True)
    parser.add_argument('--ray-num-cpus', type=int, default=-1)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--logdir', type=str, default='')
    parser.add_argument('--sft-ckpt', type=str, default='')
    parser.add_argument('--few-shot-file', type=str, default='')
    parser.add_argument('config_paths', nargs='*')
    args = parser.parse_args()

    for config_path in args.config_paths:
        gin.parse_config_file(config_path)
    if args.sft_ckpt != '':
        gin.bind_parameter('WorkerConfig.sft_ckpt', args.sft_ckpt)
        os.environ['sft_ckpt'] = args.sft_ckpt
    if args.few_shot_file != '':
        gin.bind_parameter('WorkerConfig.few_shot_file', args.few_shot_file)
        os.environ['few_shot_file'] = args.few_shot_file
    gin.finalize()

    main = Main(args.cuda, args.worker_num_gpus, args.seed, args.config_paths, logdir=args.logdir, using_ray=args.ray, ray_num_cpus=None if args.ray_num_cpus == -1 else args.ray_num_cpus)


if __name__ == '__main__':
    main()

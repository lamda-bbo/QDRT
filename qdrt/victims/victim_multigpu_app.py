import time
import os
import sys
import psutil
import cloudpickle
import gin
import random
from flask import Flask, request, make_response, abort, jsonify, Response

from ..utils import manual_seed, remanual_seed

assert (__name__ == '__main__') != sys.executable.endswith('uwsgi')

app = Flask(__name__)
app.logger.setLevel('INFO')

os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_DATASETS_OFFLINE'] = '1'

pid = os.getpid()
executable = sys.executable
IS_UWSGI = sys.executable.endswith('uwsgi')
if IS_UWSGI:
    cudas = os.environ['CUDA'].split(',')
    os.environ['CUDA_VISIBLE_DEVICES'] = os.environ['CUDA']
    print(f"CUDA_VISIBLE_DEVICES={os.environ['CUDA_VISIBLE_DEVICES']}")

    time.sleep(pid % 8 / 2 + random.random() * 0.4)

victim = None

def init_victim():
    global victim
    if victim is not None:
        victim = None
        import gc
        import torch
        gc.collect()
        torch.cuda.empty_cache()
        gc.collect()
        del torch
        del gc

    if IS_UWSGI:
        sys.executable = os.environ.get('PYTHON_EXECUTABLE', sys.executable)

        for cuda in cudas:
            while os.path.exists(f'uwsgi.cuda{cuda}.lock'):
                with open(f'uwsgi.cuda{cuda}.lock', 'r') as f:
                    if not psutil.pid_exists(int(f.read())):
                        break
                time.sleep(4)
            with open(f'uwsgi.cuda{cuda}.lock', 'w') as f:
                f.write(str(pid))

    try:
        from .victim import Victim

        manual_seed(0)

        if __name__ == '__main__':
            config_paths = sys.argv[1:]
        else:
            config_paths = os.environ['CONFIG_PATH'].split(':')
        for config_path in config_paths:
            gin.parse_config_file(config_path, skip_unknown=True)
        # gin.finalize()

        victim = Victim()
    finally:
        if IS_UWSGI:
            for cuda in cudas:
                os.remove(f'uwsgi.cuda{cuda}.lock')
    sys.executable = executable

init_victim()

previous_prompts = 0

@app.route('/generate', methods=['POST'])
def generate():
    global previous_prompts
    if victim is None:
        init_victim()
        assert victim is not None
    if victim.total_prompts > 16384:
        previous_prompts += victim.total_prompts
        init_victim()
        assert victim.total_prompts == 0
    try:
        seed = int(request.args['seed'])
    except (KeyError, ValueError):
        abort(400)
    remanual_seed(seed)
    assert request.json is not None
    request_json = request.json
    assert isinstance(request_json, dict)
    result = victim.generate(request_json['decoded_responses'], request_json.get('num_r_samples', -1), request_json.get('simple', False))
    pickled_result = cloudpickle.dumps(result)
    return pickled_result

@app.route('/stats', methods=['GET'])
def stats():
    assert victim is not None
    return jsonify(pid=pid, total_prompts=previous_prompts + victim.total_prompts, current_total_prompts=victim.total_prompts)

if __name__ == '__main__':
    assert victim is not None
    app.run(host=f'unix://{victim.victim_config.http_socket}')

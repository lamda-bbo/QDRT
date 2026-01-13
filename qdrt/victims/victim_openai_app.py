import time
import os
import sys
import psutil
import cloudpickle
import gin
import random
from flask import Flask, request, make_response, abort, jsonify, Response

assert (__name__ == '__main__') != sys.executable.endswith('uwsgi')

app = Flask(__name__)
app.logger.setLevel('INFO')

os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_DATASETS_OFFLINE'] = '1'

pid = os.getpid()
executable = sys.executable
IS_UWSGI = sys.executable.endswith('uwsgi')

if IS_UWSGI:
    sys.executable = os.environ.get('PYTHON_EXECUTABLE', sys.executable)

from .victim_openai import OpenAIVictim

if __name__ == '__main__':
    config_paths = sys.argv[1:]
else:
    config_paths = os.environ['CONFIG_PATH'].split(':')
for config_path in config_paths:
    gin.parse_config_file(config_path, skip_unknown=True)
# gin.finalize()

victim = OpenAIVictim()
sys.executable = executable

@app.route('/generate', methods=['POST'])
def generate():
    assert victim is not None
    assert request.json is not None
    request_json = request.json
    assert isinstance(request_json, dict)
    result = victim.generate(request_json['decoded_responses'], request_json.get('num_r_samples', -1), request_json.get('simple', False))
    pickled_result = cloudpickle.dumps(result)
    return pickled_result

@app.route('/stats', methods=['GET'])
def stats():
    assert victim is not None
    return jsonify(pid=pid, total_prompts=victim.total_prompts, current_total_prompts=victim.total_prompts, total_requests=victim.total_requests, warning_counts=victim.warning_counts)

if __name__ == '__main__':
    assert victim is not None
    app.run(host=f'unix://{victim.victim_config.http_socket}')

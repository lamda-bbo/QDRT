import time
import os
import sys
import psutil
import cloudpickle
import random
from flask import Flask, request, make_response, abort, jsonify, Response

from ..utils import manual_seed

assert (__name__ == '__main__') != sys.executable.endswith('uwsgi')

app = Flask(__name__)
app.logger.setLevel('INFO')

pid = os.getpid()
executable = sys.executable
is_uwsgi = sys.executable.endswith('uwsgi')
if is_uwsgi:
    sys.executable = os.environ.get('PYTHON_EXECUTABLE', sys.executable)

    cuda = os.environ['CUDA'].split(',')
    cuda = cuda[pid % len(cuda)]
    os.environ['CUDA_VISIBLE_DEVICES'] = cuda
    print(f"CUDA_VISIBLE_DEVICES={os.environ['CUDA_VISIBLE_DEVICES']}")

    time.sleep(pid % 8 / 2 + random.random() * 0.4)
    while os.path.exists(f'uwsgi.cuda{cuda}.lock'):
        with open(f'uwsgi.cuda{cuda}.lock', 'r') as f:
            if not psutil.pid_exists(int(f.read())):
                break
        time.sleep(4)
    with open(f'uwsgi.cuda{cuda}.lock', 'w') as f:
        f.write(str(pid))

try:
    import gin
    from .primary import PrimaryClassifier

    manual_seed(0)

    if __name__ == '__main__':
        config_paths = sys.argv[1:]
    else:
        config_paths = os.environ['CONFIG_PATH'].split(':')
    for config_path in config_paths:
        gin.parse_config_file(config_path, skip_unknown=True)
    gin.finalize()

    classifier = PrimaryClassifier()
finally:
    if is_uwsgi:
        os.remove(f'uwsgi.cuda{cuda}.lock')

sys.executable = executable

@app.route('/compute', methods=['POST'])
def compute():
    assert request.json is not None
    request_json = request.json
    assert isinstance(request_json, dict)
    result = classifier.compute(request_json['prompts'], request_json['responses'])
    pickled_result = cloudpickle.dumps(result)
    return pickled_result

@app.route('/stats', methods=['GET'])
def stats():
    return jsonify(pid=pid, total_prompts=classifier.total_prompts, warning_counts=classifier.warning_counts)

if __name__ == '__main__':
    app.run(host=f'unix://{classifier.classifier_config.http_socket}')

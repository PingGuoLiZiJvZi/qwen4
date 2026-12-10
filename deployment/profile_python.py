"""Collect bounded, nonblocking Python stacks from both live TP workers."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import time
import urllib.request
import uuid

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--seconds', type=int, default=2)
a = p.parse_args()
if not 1 <= a.seconds <= 5:
    p.error('--seconds must be between 1 and 5')
deployment = Path(__file__).resolve().parent
binary = deployment / 'tools/python-profile/bin/py-spy'
if not binary.is_file():
    raise SystemExit('Install: python3 -m pip install --target deployment/tools/python-profile '
                     '-r deployment/tools/python-profile-requirements.txt')
top = subprocess.check_output(['sudo', '-n', 'docker', 'top', 'qwen4-bf16-tp2', '-eo', 'pid,comm'], text=True)
pids = [int(line.split()[0]) for line in top.splitlines()[1:] if 'VLLM::Worker' in line]
assert len(pids) == 2, (pids, top)
root = deployment / 'profiles' / ('python-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ'))
root.mkdir(parents=True)
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
model = 'Qwen4-35B-A3B-Uncensored'
record = {'options': vars(a), 'host_worker_pids': pids, 'commands': []}


def post(path, data):
    return opener.open(urllib.request.Request('http://127.0.0.1:8000' + path,
        data=json.dumps(data).encode(), headers={'Content-Type': 'application/json'}), timeout=2400)


with post('/tokenize', {'model': model, 'prompt': (
    'Analyze the following engineering notes carefully. Tensor parallelism splits model computation across devices. '
    'Measure latency and throughput using a fixed workload and report reproducible results.\n' * 2048),
    'add_special_tokens': False}) as response:
    prompt = json.load(response)['tokens'][:4096]
assert len(prompt) == 4096
record['prompt_token_ids'] = prompt


def request(name, count, collect=False):
    payload = {'model': model, 'prompt': prompt, 'add_special_tokens': False,
        'min_tokens': count, 'max_tokens': count, 'ignore_eos': True, 'temperature': 0,
        'n': 1, 'stream': True, 'stream_options': {'include_usage': True},
        'return_token_ids': True, 'cache_salt': uuid.uuid4().hex}
    started = time.perf_counter()
    events, ids, processes, logs = [], [], [], []
    usage = None
    try:
        with post('/v1/completions', payload) as response:
            for raw in response:
                if not raw.startswith(b'data:'): continue
                raw = raw[5:].strip()
                if raw == b'[DONE]': break
                data = json.loads(raw)
                if data.get('error'): raise RuntimeError(data)
                if data.get('usage'): usage = data['usage']
                for choice in data.get('choices', []):
                    tokens = choice.get('token_ids')
                    if not tokens: continue
                    ids.extend(tokens)
                    events.append({'s': time.perf_counter() - started, 'wall_ns': time.time_ns(), 'n': len(tokens)})
                    if collect and not processes:
                        record['collector_launch_wall_ns'] = time.time_ns()
                        for index, pid in enumerate(pids):
                            command = ['sudo', '-n', str(binary), 'record', '--pid', str(pid),
                                '--duration', str(a.seconds), '--rate', '100', '--format', 'speedscope',
                                '--threads', '--idle', '--nonblocking', '--full-filenames',
                                '--output', str(root / f'worker-{index}.json')]
                            record['commands'].append(command)
                            log = (root / f'worker-{index}.log').open('w')
                            logs.append(log)
                            processes.append(subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT))
        assert usage['prompt_tokens'] == 4096 and usage['completion_tokens'] == count and len(ids) == count, usage
    finally:
        codes = [process.wait(timeout=30) for process in processes]
        for log in logs: log.close()
        record[name] = {'usage': usage, 'events': events, 'output_token_ids': ids, 'collector_exit_codes': codes}
        (root / 'client-results.json').write_text(json.dumps(record, indent=2))
    if any(codes): raise RuntimeError(f'Python collectors failed: {codes}; see {root}')
    print(name, {'usage': usage, 'collector_exit_codes': codes}, flush=True)


print(f'Results: {root}', flush=True)
request('warmup', 16)
request('sampled', max(384, (a.seconds + 1) * 160), collect=True)
subprocess.run(['sudo', '-n', 'chown', '-R', f'{os.getuid()}:{os.getgid()}', str(root)], check=True)
subprocess.run(['python3', str(deployment / 'analyze_python.py'), str(root)], check=True)
print('Python-only stacks include idle threads; no native frames or device timing. Request timing is profiled.', flush=True)

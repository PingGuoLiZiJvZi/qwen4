"""Sample hardware HBM/LLC counters during a bounded decode request."""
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
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
root = Path(__file__).resolve().parent / 'profiles' / ('memory-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ'))
root.mkdir(parents=True)
container_root = '/deployment/profiles/' + root.name
model = 'Qwen4-35B-A3B-Uncensored'


def post(path, data):
    return opener.open(urllib.request.Request('http://127.0.0.1:8000' + path,
        data=json.dumps(data).encode(), headers={'Content-Type': 'application/json'}), timeout=2400)


with post('/tokenize', {'model': model, 'prompt': (
    'Analyze the following engineering notes carefully. Tensor parallelism splits model computation across devices. '
    'Measure latency and throughput using a fixed workload and report reproducible results.\n' * 2048),
    'add_special_tokens': False}) as response:
    prompt = json.load(response)['tokens'][:4096]
assert len(prompt) == 4096
command = ['sudo', '-n', 'docker', 'exec', 'qwen4-bf16-tp2', 'msprof',
    f'--output={container_root}/hardware', '--sys-devices=0,1', f'--sys-period={a.seconds}',
    '--sys-hardware-mem=on', '--sys-hardware-mem-freq=100', '--llc-profiling=read']
record = {'options': vars(a), 'command': command, 'prompt_token_ids': prompt}


def request(name, count, collect=False):
    payload = {'model': model, 'prompt': prompt, 'add_special_tokens': False,
        'min_tokens': count, 'max_tokens': count, 'ignore_eos': True, 'temperature': 0,
        'n': 1, 'stream': True, 'stream_options': {'include_usage': True},
        'return_token_ids': True, 'cache_salt': uuid.uuid4().hex}
    started = time.perf_counter(); events = []; ids = []; usage = None; process = None
    with (root / 'collector.log').open('a') as log:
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
                        if collect and process is None:
                            record['collector_launch_wall_ns'] = time.time_ns()
                            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
            assert usage['prompt_tokens'] == 4096 and usage['completion_tokens'] == count and len(ids) == count, usage
        finally:
            if process is not None:
                record['collector_exit_code'] = process.wait(timeout=45)
            record[name] = {'usage': usage, 'events': events, 'output_token_ids': ids}
            (root / 'client-results.json').write_text(json.dumps(record, indent=2))
    print(name, {'usage': usage, 'collector_exit_code': record.get('collector_exit_code')}, flush=True)


print(f'Results: {root}', flush=True)
request('warmup', 32)
request('sampled', max(512, (a.seconds + 1) * 256), collect=True)
subprocess.run(['sudo', '-n', 'docker', 'exec', 'qwen4-bf16-tp2', 'chown', '-R',
                f'{os.getuid()}:{os.getgid()}', container_root], check=True)
if record.get('collector_exit_code') != 0:
    raise SystemExit('Hardware collector failed; see collector.log')
subprocess.run(['python3', str(Path(__file__).with_name('analyze_hbm.py')), str(root)], check=True)
print('HBM summary uses samples inside decode; request timing is profiled.', flush=True)

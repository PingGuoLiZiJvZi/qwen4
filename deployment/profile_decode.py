"""Measure a serial baseline and capture a bounded decode window."""
import argparse
import json
from pathlib import Path
import time
import urllib.request
import uuid
from datetime import datetime, timezone


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError('must be a positive integer')
    return number


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--input-tokens', type=positive, default=4096)
parser.add_argument('--decode-offset', type=int, default=0,
                    help='decode tokens before the capture window; prompt stays unchanged')
parser.add_argument('--steps', type=positive, default=8)
parser.add_argument('--metric', default='PipeUtilization', choices=[
    'PipeUtilization', 'ArithmeticUtilization', 'Memory', 'MemoryL0',
    'MemoryUB', 'ResourceConflictRatio', 'L2Cache', 'MemoryAccess', 'AiCoreNone'])
parser.add_argument('--l2-cache', action='store_true')
parser.add_argument('--device-only', action='store_true', help='omit CPU activity collection')
args = parser.parse_args()
if args.decode_offset < 0:
    parser.error('--decode-offset must be nonnegative')

base = 'http://127.0.0.1:8000'
model = 'Qwen4-35B-A3B-Uncensored'
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
root = Path(__file__).resolve().parent / 'profiles' / run_id
root.mkdir(parents=True)
prefix = f'decode{args.input_tokens}_offset{args.decode_offset}_{args.metric}_{run_id}'
results = {'options': vars(args), 'profile_prefix': prefix}


def post(path, data):
    request = urllib.request.Request(base + path, data=json.dumps(data).encode(),
                                     headers={'Content-Type': 'application/json'})
    return opener.open(request, timeout=2400)


with post('/tokenize', {'model': model, 'prompt': (
    'Analyze the following engineering notes carefully. Tensor parallelism splits '
    'model computation across devices. Measure latency and throughput using a fixed '
    'workload and report reproducible results.\n' * (args.input_tokens // 20 + 1024)),
    'add_special_tokens': False}) as response:
    prompt = json.load(response)['tokens'][:args.input_tokens]
assert len(prompt) == args.input_tokens
results['prompt_token_ids'] = prompt


def run(name, count):
    payload = {'model': model, 'prompt': prompt, 'add_special_tokens': False,
               'max_tokens': count, 'min_tokens': count, 'ignore_eos': True,
               'temperature': 0, 'n': 1, 'stream': True,
               'stream_options': {'include_usage': True}, 'return_token_ids': True,
               'cache_salt': uuid.uuid4().hex}
    start = time.perf_counter()
    events, token_ids, usage = [], [], None
    with post('/v1/completions', payload) as response:
        for raw in response:
            if not raw.startswith(b'data:'):
                continue
            raw = raw[5:].strip()
            if raw == b'[DONE]':
                break
            data = json.loads(raw)
            if data.get('error'):
                raise RuntimeError(data)
            if data.get('usage'):
                usage = data['usage']
            for choice in data.get('choices', []):
                if choice.get('token_ids'):
                    token_ids.extend(choice['token_ids'])
                    events.append({'s': time.perf_counter() - start,
                                   'n': len(choice['token_ids'])})
    assert usage['prompt_tokens'] == args.input_tokens, usage
    assert usage['completion_tokens'] == count, usage
    assert sum(event['n'] for event in events) == count
    result = {'usage': usage, 'events': events, 'ttft_s': events[0]['s'],
              'output_token_ids': token_ids,
              'decode_tps': (count - 1) / (events[-1]['s'] - events[0]['s'])}
    results[name] = result
    (root / 'client-results.json').write_text(json.dumps(results, indent=2))
    print(name, {key: value for key, value in result.items()
                 if key not in ('events', 'output_token_ids')}, flush=True)


print(f'Results: {root}', flush=True)
print(f'Profile: {prefix}; bounded {args.steps} steps after offset {args.decode_offset}', flush=True)
run('warmup', 32)
run('baseline', 64)
start_options = {'profile_prefix': prefix, 'delay_iterations': args.decode_offset + 4,
                 'max_iterations': args.steps,
                 'profiler_kwargs': {'aic_metrics': args.metric, 'l2_cache': args.l2_cache}}
if args.device_only:
    start_options['profiler_kwargs']['activities'] = ['NPU']
results['start_profile'] = start_options
with post('/start_profile', start_options) as response:
    print('start_profile', response.status, flush=True)
try:
    run('profiled', args.decode_offset + args.steps + 24)
finally:
    with post('/stop_profile', {}) as response:
        print('stop_profile', response.status, flush=True)
print('Capture finished; profiled timing includes instrumentation overhead.', flush=True)

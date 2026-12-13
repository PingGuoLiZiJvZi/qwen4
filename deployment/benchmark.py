#!/usr/bin/env python3
"""Serial 4096-in/4096-out benchmark using actual streamed token IDs."""
import argparse
import datetime
import json
import pathlib
import statistics
import sys
import time
import urllib.error
import urllib.request
import uuid

INPUT_TOKENS = OUTPUT_TOKENS = 4096
MODEL = 'Qwen4-35B-A3B-Uncensored'
BASE = 'http://127.0.0.1:8000'
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def positive_int(value):
    count = int(value)
    if count < 1:
        raise argparse.ArgumentTypeError('次数必须是正整数')
    return count


def post(path, payload, timeout=60):
    request = urllib.request.Request(
        BASE + path, data=json.dumps(payload).encode(),
        headers={'Content-Type': 'application/json'},
    )
    try:
        return OPENER.open(request, timeout=timeout)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f'HTTP {exc.code}: {exc.read().decode()}') from exc


def make_prompt():
    text = ('Analyze the following engineering notes carefully. Tensor parallelism '
            'splits model computation across devices. Measure latency and throughput '
            'using a fixed workload and report reproducible results.\n') * 512
    with post('/tokenize', {'model': MODEL, 'prompt': text,
                           'add_special_tokens': False}) as response:
        tokens = json.load(response)['tokens']
    if len(tokens) < INPUT_TOKENS:
        raise RuntimeError('Tokenizer returned too few prompt tokens')
    return tokens[:INPUT_TOKENS]


def run_one(prompt, number):
    payload = {
        'model': MODEL, 'prompt': prompt, 'add_special_tokens': False,
        'max_tokens': OUTPUT_TOKENS, 'min_tokens': OUTPUT_TOKENS,
        'ignore_eos': True, 'temperature': 0, 'n': 1,
        'stream': True, 'stream_options': {'include_usage': True},
        'return_token_ids': True,
        # Each run must really prefill 4096 tokens, even with prefix caching on.
        'cache_salt': uuid.uuid4().hex,
    }
    label = '冷启动预热' if number == 0 else f'热请求第 {number} 遍'
    start = time.perf_counter()
    first = last = None
    usage = None
    response_metrics = None
    token_ids, events = [], []
    finished = None
    saw_done = False
    with post('/v1/completions', payload, timeout=3600) as response:
        for raw in response:
            line = raw.decode('utf-8').strip()
            if not line.startswith('data:'):
                continue
            data = line[5:].strip()
            if data == '[DONE]':
                saw_done = True
                break
            chunk = json.loads(data)
            if 'error' in chunk:
                raise RuntimeError(str(chunk['error']))
            if chunk.get('usage'):
                usage = chunk['usage']
            if chunk.get('metrics'):
                response_metrics = chunk['metrics']
            for choice in chunk.get('choices', []):
                if choice['index'] != 0:
                    raise RuntimeError('Expected batch=1, n=1')
                ids = choice.get('token_ids') or []
                if ids:
                    now = time.perf_counter()
                    if first is None:
                        first = now
                        print(f'{label}首 token：TTFT={first-start:.4f}s', flush=True)
                    last = now
                    token_ids.extend(ids)
                    events.append({'elapsed_s': now-start, 'token_count': len(ids)})
                    if len(token_ids) // 512 > (len(token_ids)-len(ids)) // 512:
                        print(f'{label} decode：{len(token_ids)}/{OUTPUT_TOKENS}', flush=True)
                if choice.get('finish_reason'):
                    finished = choice['finish_reason']
    end = time.perf_counter()
    if not saw_done or usage is None or first is None or last is None:
        raise RuntimeError('Incomplete stream: missing DONE, usage, or token IDs')
    if usage['prompt_tokens'] != INPUT_TOKENS or usage['completion_tokens'] != OUTPUT_TOKENS:
        raise RuntimeError(f'Wrong input/output lengths: {usage}')
    if len(token_ids) != OUTPUT_TOKENS or events[0]['token_count'] != 1:
        raise RuntimeError(f'Expected exactly {OUTPUT_TOKENS} streamed tokens and one token in first event')
    decode_seconds = last-first
    if decode_seconds <= 0:
        raise RuntimeError('Invalid decode duration')
    return {
        'run': number, 'phase': 'cold' if number == 0 else 'hot', 'prompt_tokens': usage['prompt_tokens'],
        'completion_tokens': usage['completion_tokens'], 'batch_size': 1,
        'ttft_s': first-start, 'decode_s': decode_seconds,
        'decode_tokens': OUTPUT_TOKENS-1,
        'decode_tokens_per_s': (OUTPUT_TOKENS-1)/decode_seconds,
        'total_s': end-start, 'finish_reason': finished,
        'usage': usage, 'token_events': events, 'output_token_ids': token_ids,
        'cache_salt': payload['cache_salt'],
        'response_metrics': response_metrics,
    }


def main():
    parser = argparse.ArgumentParser(description=f'batch=1，{INPUT_TOKENS}-in/{OUTPUT_TOKENS}-out；固定 1 遍冷启动预热不计统计，再运行指定遍数热请求')
    parser.add_argument('count', nargs='?', default=1, type=positive_int, help='热请求遍数，默认 1；额外固定 1 遍冷启动预热')
    args = parser.parse_args()
    out_dir = pathlib.Path(__file__).resolve().parent / 'benchmarks'
    out_dir.mkdir(exist_ok=True)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    output = out_dir / (stamp + '.json')
    result = {'model': MODEL, 'input_tokens': INPUT_TOKENS, 'output_tokens': OUTPUT_TOKENS,
              'batch_size': 1, 'requested_hot_runs': args.count, 'warmup_runs': 1, 'cold_run': None,
              'prefix_reuse': False, 'runs': [], 'status': 'running',
              'decode_formula': 'sum(completion_tokens-1) / sum(last_token_time-first_token_time)',
              'ttft_definition': 'client request start to first generated token; includes prefill and scheduling'}
    def save():
        output.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    try:
        prompt = make_prompt()
        result['prompt_token_ids'] = prompt
        save()
        print(f'{INPUT_TOKENS}-in / {OUTPUT_TOKENS}-out，batch=1；固定 1 遍冷启动预热 + {args.count} 遍热请求', flush=True)
        print(f'结果文件：{output}', flush=True)
        print('开始冷启动预热（不计入汇总）', flush=True)
        result['cold_run'] = run_one(prompt, 0)
        save()
        print('冷启动预热完成，开始统计热请求', flush=True)
        for index in range(1, args.count+1):
            row = run_one(prompt, index)
            result['runs'].append(row)
            save()
            print(f'热请求第 {index}/{args.count} 遍：TTFT={row["ttft_s"]:.4f}s，'
                  f'decode={row["decode_tokens_per_s"]:.3f} tokens/s', flush=True)
            spec = (row.get('response_metrics') or {}).get('speculative_decoding')
            if spec:
                print(f'投机解码 K={spec["num_spec_tokens"]}：'
                      f'平均接受长度={spec["mean_acceptance_length"]:.4f} tokens/轮，'
                      f'draft 接受率={spec["draft_acceptance_rate"]:.2%}', flush=True)
        rows = result['runs']
        summary = {
            'completed_hot_runs': len(rows),
            'prefill_mean_ttft_s': statistics.mean(row['ttft_s'] for row in rows),
            'decode_tokens_per_s': sum(row['decode_tokens'] for row in rows) / sum(row['decode_s'] for row in rows),
            'decode_mean_run_tokens_per_s': statistics.mean(row['decode_tokens_per_s'] for row in rows),
        }
        result.update(status='complete', summary=summary)
        save()
        print(f'\n完成 {len(rows)} 遍热请求（冷启动预热不计）：prefill 平均 TTFT={summary["prefill_mean_ttft_s"]:.4f}s，'
              f'decode 吞吐={summary["decode_tokens_per_s"]:.3f} tokens/s', flush=True)
    except (Exception, KeyboardInterrupt) as exc:
        result.update(status='failed', error=str(exc) or 'interrupted')
        save()
        print(f'测试未完成：{result["error"]}；结果保存在 {output}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())

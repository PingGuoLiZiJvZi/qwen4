#!/usr/bin/env python3
"""Interactive streaming chat; conversation and timings stay in process memory."""
import argparse
import http.client
import json
import sys
import time
import urllib.error
import urllib.request

MODEL = 'Qwen4-35B-A3B-Uncensored'


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError('必须是正整数')
    return number


def temperature(value):
    number = float(value)
    if not 0 <= number <= 2:
        raise argparse.ArgumentTypeError('temperature 必须在 0 到 2 之间')
    return number


def chat_turn(opener, args, messages):
    payload = {
        'model': args.model, 'messages': messages, 'n': 1,
        'max_tokens': args.max_tokens, 'temperature': args.temperature,
        'stream': True, 'stream_options': {'include_usage': True},
        'return_token_ids': True, 'include_reasoning': True,
    }
    request = urllib.request.Request(
        args.base_url.rstrip('/') + '/chat/completions',
        data=json.dumps(payload, ensure_ascii=False).encode('utf-8'),
        headers={'Content-Type': 'application/json'},
    )
    answer = []
    first = last = None
    first_count = count = 0
    usage = None
    speculative = None
    done = False
    finish = None
    thinking = False
    print('Qwen4：', end='', flush=True)
    start = time.perf_counter()
    try:
        with opener.open(request, timeout=3600) as response:
            for raw in response:
                line = raw.decode('utf-8').strip()
                if not line.startswith('data:'):
                    continue
                data = line[5:].strip()
                if data == '[DONE]':
                    done = True
                    break
                chunk = json.loads(data)
                if chunk.get('error'):
                    raise RuntimeError(str(chunk['error']))
                if chunk.get('usage'):
                    usage = chunk['usage']
                metrics = chunk.get('metrics') or {}
                if metrics.get('speculative_decoding'):
                    speculative = metrics['speculative_decoding']
                for choice in chunk.get('choices', []):
                    if choice.get('index', 0) != 0:
                        raise RuntimeError('收到非单回复结果')
                    ids = choice.get('token_ids') or []
                    if ids:
                        now = time.perf_counter()
                        if first is None:
                            first, first_count = now, len(ids)
                        last = now
                        count += len(ids)
                    delta = choice.get('delta') or {}
                    reasoning = delta.get('reasoning') or delta.get('reasoning_content')
                    if reasoning:
                        if not thinking:
                            print('\n<think>\n', end='', flush=True)
                            thinking = True
                        print(reasoning, end='', flush=True)
                    content = delta.get('content')
                    if content:
                        if thinking:
                            print('\n</think>\n', end='', flush=True)
                            thinking = False
                        print(content, end='', flush=True)
                        answer.append(content)
                    finish = choice.get('finish_reason') or finish
    finally:
        if thinking:
            print('\n</think>', end='', flush=True)
        print(flush=True)
    if not done or finish is None:
        raise RuntimeError('回复流未完整结束；本轮未加入上下文')
    if first is None or usage is None or count != usage.get('completion_tokens'):
        print('统计不可用：服务未返回完整 token IDs/usage；不估算 TPS。', flush=True)
    else:
        duration = last - first
        tps = f'{(count-first_count)/duration:.3f} tokens/s' if duration > 0 and count > first_count else 'N/A（不足两个 token 批次）'
        print(f'[TTFT {first-start:.4f}s | decode TPS {tps} | 输入 {usage.get("prompt_tokens", "?")} tokens | 输出 {count} tokens]', flush=True)
    if speculative:
        steps = speculative.get('num_spec_steps', 0)
        length = speculative.get('mean_acceptance_length')
        rate = speculative.get('draft_acceptance_rate')
        if length is not None and rate is not None:
            print(f'[MTP K={speculative.get("num_spec_tokens", "?")} | 平均推进 {length:.4f} tokens/轮（含主模型token） | '
                  f'draft接受率 {rate:.2%} | verify {steps} 轮]', flush=True)
    else:
        print('[服务未返回本轮MTP统计]', flush=True)
    if finish == 'length':
        print(f'[达到本轮 {args.max_tokens} tokens 上限]', flush=True)
    return ''.join(answer)


def main():
    parser = argparse.ArgumentParser(description='终端多轮对话；只显示每轮TTFT/TPS，不保存记录')
    parser.add_argument('--base-url', default='http://127.0.0.1:8000/v1', help='服务的 /v1 地址')
    parser.add_argument('--model', default=MODEL)
    parser.add_argument('--max-tokens', type=positive_int, default=4096, help='每轮最多生成token数，默认4096')
    parser.add_argument('--temperature', type=temperature, default=0.6)
    args = parser.parse_args()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    messages = []
    print('Qwen4 多轮对话；/clear 清空上下文，/exit 退出，Ctrl+C 或 Ctrl+D 退出。')
    print(f'temperature={args.temperature:g}，每轮最多 {args.max_tokens} tokens；对话和统计仅驻留内存，不写入文件。')
    while True:
        try:
            prompt = input('\n你：').strip()
            if prompt in ('/exit', '/quit'):
                break
            if prompt == '/clear':
                messages.clear()
                print('上下文已清空。')
                continue
            if not prompt:
                continue
            pending = [*messages, {'role': 'user', 'content': prompt}]
            try:
                answer = chat_turn(opener, args, pending)
            except urllib.error.HTTPError as exc:
                print(f'请求失败：HTTP {exc.code}：{exc.read().decode("utf-8", errors="replace")}', file=sys.stderr)
                continue
            except (OSError, ValueError, RuntimeError, http.client.HTTPException) as exc:
                print(f'请求失败：{exc}；本轮未加入上下文。', file=sys.stderr)
                if isinstance(exc, urllib.error.URLError):
                    print('请先启动服务并等待就绪：./qwen4.sh dev；用 ./qwen4.sh logs 查看启动进度。', file=sys.stderr)
                continue
            messages = [*pending, {'role': 'assistant', 'content': answer}]
        except (EOFError, KeyboardInterrupt):
            print('\n已退出对话。')
            break
    return 0


if __name__ == '__main__':
    sys.exit(main())

"""Read-only Docker/startup evidence for a local API without /server_info."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import ipaddress
import json
from pathlib import Path
import re
import socket
import subprocess
import urllib.error
from urllib.parse import urlsplit

DEFAULT_CONTAINER = 'qwen4-bf16-tp2'
ENV_KEYS = {'MAX_MODEL_LEN', 'MAX_NUM_SEQS', 'MTP_TOKENS', 'COMPILATION_CONFIG',
            'QWEN4_GRAPH_METRICS', 'QWEN4_ITERATION_TIMING', 'QWEN4_DEV',
            'HCCL_OP_EXPANSION_MODE', 'TASK_QUEUE_ENABLE'}
INSPECT_TEMPLATE = ('{"container_id":{{json .Id}},"container_name":{{json .Name}},'
                    '"started_at":{{json .State.StartedAt}},"running":{{json .State.Running}},'
                    '"pid":{{json .State.Pid}},"network_mode":{{json .HostConfig.NetworkMode}},'
                    '"ports":{{json .NetworkSettings.Ports}},"environment":{{json .Config.Env}}}')


def command_text(command: list[str], *, merge_stderr: bool = False) -> str:
    return subprocess.check_output(command, text=True,
                                   stderr=subprocess.STDOUT if merge_stderr else subprocess.PIPE,
                                   timeout=30)


def docker_logs(live: dict) -> str:
    # Docker preserves the container's stdout/stderr channels. vLLM startup
    # records can be on either, so both are evidence; inspect remains JSON-only.
    return command_text(['sudo', '-n', 'docker', 'logs', '--timestamps', '--since',
                         live['started_at'], live['container_id']], merge_stderr=True)


def inspect_container(container: str) -> dict:
    command = ['sudo', '-n', 'docker', 'inspect', '--format', INSPECT_TEMPLATE, '--', container]
    raw = command_text(command)
    try:
        info = json.loads(raw)
    except (TypeError, ValueError):
        raise ValueError('Docker inspect did not return structured service identity') from None
    # Persist only relevant deployment flags; never dump unrelated environment secrets.
    info['environment'] = {key: value for entry in (info.get('environment') or [])
                           for key, sep, value in [entry.partition('=')] if sep and key in ENV_KEYS}
    info['container_name'] = str(info.get('container_name', '')).lstrip('/')
    if (not info.get('container_id') or not info.get('started_at') or
            info.get('running') is not True or type(info.get('pid')) is not int or info['pid'] <= 0):
        raise ValueError('Docker service container is not running with a valid ID/StartedAt/PID')
    return info


def local_addresses(base_url: str) -> tuple[object, list[str]]:
    url = urlsplit(base_url)
    if (url.scheme not in ('http', 'https') or not url.hostname or url.username or url.password
            or url.path not in ('', '/') or url.query or url.fragment):
        raise ValueError('automatic Docker fallback requires a root loopback HTTP(S) URL')
    if url.hostname.lower() == 'localhost':
        addresses = sorted({row[4][0] for row in socket.getaddrinfo(
            'localhost', url.port or (443 if url.scheme == 'https' else 80), type=socket.SOCK_STREAM)})
    else:
        addresses = [url.hostname]
    try:
        valid = addresses and all(ipaddress.ip_address(address).is_loopback for address in addresses)
    except ValueError:
        valid = False
    if not valid:
        raise ValueError('automatic Docker fallback is only available for loopback URLs; remote services need /server_info or explicit endpoint evidence')
    return url, addresses


def verify_port_binding(base_url: str, live: dict, server_url: str) -> dict:
    url, addresses = local_addresses(base_url)
    server = urlsplit(server_url)
    if server.scheme != url.scheme or server.port is None:
        raise ValueError('HTTP scheme/port differs from the actual API startup URL')
    if live.get('network_mode') == 'host':
        raise ValueError('automatic Docker fallback cannot prove a host-network listener; use authoritative /server_info or explicit endpoint evidence')
    published = (live.get('ports') or {}).get(f'{server.port}/tcp') or []
    host_port = url.port or (443 if url.scheme == 'https' else 80)
    matches = []
    for address in addresses:
        target = ipaddress.ip_address(address)
        found = [binding for binding in published
                 if str(binding.get('HostPort')) == str(host_port)
                 and (binding.get('HostIp') == address or
                      binding.get('HostIp') == ('0.0.0.0' if target.version == 4 else '::'))]
        if not found:
            raise ValueError(f'API URL port is not published by the inspected container for {address}; use literal 127.0.0.1/::1 if localhost is ambiguous')
        matches.extend(found)
    return {'base_url': base_url.rstrip('/'), 'container_api_url_from_startup': server_url,
            'internal_tcp_port': server.port, 'published_host_port': host_port,
            'loopback_addresses_verified': addresses, 'matching_docker_bindings': matches,
            'verified': True}


def parse_startup(log: str) -> dict:
    lines = log.splitlines()
    engine_indices = [i for i, line in enumerate(lines) if 'Initializing a V1 LLM engine' in line and 'with config:' in line]
    if not engine_indices:
        raise ValueError('current container logs have no actual EngineCore startup config')
    engine_index = engine_indices[-1]
    engine = lines[engine_index]
    startup = next((line for line in reversed(lines[:engine_index]) if 'non-default args:' in line), '')
    seqs = re.search(r"['\"]max_num_seqs['\"]\s*:\s*(\d+)", startup)
    length = re.search(r'max_seq_len\s*=\s*(\d+)', engine)
    captures = re.search(r"['\"]decode_cudagraph_capture_request_sizes['\"]\s*:\s*(\[[^\]]*\])", engine)
    tp = re.search(r'tensor_parallel_size\s*=\s*(\d+)', engine)
    if not seqs or not length or not captures or not tp or 'speculative_config=None' not in engine:
        raise ValueError('actual startup args/config do not establish max sequences, context, captures and MTP off')
    if 'CUDAGraphMode.FULL_DECODE_ONLY' not in engine:
        raise ValueError('actual startup config does not establish FULL_DECODE_ONLY')
    sizes = json.loads(captures.group(1))
    if not sizes or any(type(size) is not int or size < 1 for size in sizes):
        raise ValueError('actual startup capture sizes are invalid')
    after = lines[engine_index + 1:]
    finished = [line for line in after if 'Graph capturing finished' in line]
    ranks = {int(match.group(1)) for line in finished
             for match in [re.search(r'Worker_TP(\d+)\b', line)] if match}
    if not set(range(int(tp.group(1)))).issubset(ranks):
        raise ValueError('current EngineCore startup lacks completed graph capture on every TP rank')
    api_lines = [line for line in after if re.search(r'Starting vLLM.*https?://', line)]
    if not api_lines or not any('Application startup complete.' in line for line in after):
        raise ValueError('current EngineCore generation has no completed API startup')
    api_line = api_lines[-1]
    server_url = re.search(r'https?://[^\s]+', api_line).group(0).rstrip('.,')
    served = re.search(r'served_model_name\s*=\s*([^,]+)', engine)
    if not served:
        raise ValueError('actual EngineCore config has no served model name')
    served_name = served.group(1).strip().strip("'\"")
    return {'vllm_config': {'speculative_config': None,
                'scheduler_config': {'max_num_seqs': int(seqs.group(1))},
                'model_config': {'max_model_len': int(length.group(1))},
                'compilation_config': {'cudagraph_mode': 'FULL_DECODE_ONLY',
                    'decode_cudagraph_capture_request_sizes': sizes}},
            'served_model_name': served_name, 'server_url': server_url,
            'evidence': {'engine_config_line': engine, 'startup_args_line': startup,
                         'startup_graphs_complete': True, 'startup_graph_completion_lines': finished,
                         'startup_completed_tp_ranks': sorted(ranks), 'api_startup_line': api_line,
                         'startup_log_sha256': hashlib.sha256(log.encode()).hexdigest()}}


def verify_models(listing: dict, info: dict, model: str) -> None:
    candidates = [row for row in listing.get('data', []) if row.get('id') == model]
    if len(candidates) != 1 or candidates[0].get('max_model_len') != info['vllm_config']['model_config']['max_model_len']:
        raise ValueError('live /v1/models does not match the selected model and actual startup context length')
    if info.get('served_model_name') and info['served_model_name'] != model:
        raise ValueError('selected model differs from actual EngineCore served_model_name')


def _same_identity(before: dict, after: dict) -> None:
    if any(before.get(key) != after.get(key) for key in ('container_id', 'started_at', 'pid')) or after.get('running') is not True:
        raise ValueError('service identity changed while collecting configuration evidence')


def load(http, evidence_path: Path | None, validator, *, evidence_dir: Path | None = None,
         container: str = DEFAULT_CONTAINER, model: str = 'Qwen4-35B-A3B-Uncensored') -> dict:
    if evidence_path is not None:
        info = json.loads(evidence_path.read_text())
        name = info.get('container_name')
        if not isinstance(name, str) or not name:
            raise ValueError('service-config evidence requires a container_name')
        before = inspect_container(name)
        verified = validator(info, before)
        try:
            local_addresses(http.base)
        except ValueError:
            if info.get('base_url', '').rstrip('/') != http.base.rstrip('/'):
                raise ValueError('remote explicit evidence must record the exact base_url') from None
            verified['endpoint_binding_scope'] = 'explicit remote endpoint evidence; no local-port inference'
        else:
            server_url = info.get('server_url') or (info.get('evidence') or {}).get('api_startup_line', '')
            if not str(server_url).startswith(('http://', 'https://')):
                # Old explicit snapshots omitted the API line: obtain it from the same live epoch.
                logs = docker_logs(before)
                server_url = parse_startup(logs)['server_url']
            verified['endpoint_binding'] = verify_port_binding(http.base, before, server_url)
        listing = http.json('/v1/models')
        verify_models(listing, info, model)
        after = inspect_container(name)
        _same_identity(before, after)
        verified.update(model_listing=listing, evidence_file=str(evidence_path),
                        evidence_file_sha256=hashlib.sha256(evidence_path.read_bytes()).hexdigest())
        return verified
    try:
        return http.json('/server_info?config_format=json')
    except RuntimeError as exc:
        cause = exc.__cause__
        if getattr(exc, 'status_code', None) != 404 and not (isinstance(cause, urllib.error.HTTPError) and cause.code == 404):
            raise
        local_addresses(http.base)  # Never substitute local Docker config for a remote API.
    before = inspect_container(container)
    logs = docker_logs(before)
    parsed = parse_startup(logs)
    binding = verify_port_binding(http.base, before, parsed['server_url'])
    listing = http.json('/v1/models')
    info = {**parsed, **{key: before[key] for key in ('container_id', 'container_name', 'started_at', 'pid')},
            'observed_at': datetime.now(timezone.utc).isoformat(), 'base_url': http.base,
            'origin': 'automatic loopback fallback after HTTP 404: live Docker identity/port + actual startup args/EngineCore config + all-rank capture completion + live models',
            'model_listing': listing, 'endpoint_binding': binding,
            'docker_environment_context': before['environment']}
    verify_models(listing, info, model)
    after = inspect_container(container)
    _same_identity(before, after)
    verify_port_binding(http.base, after, parsed['server_url'])
    verified = validator(info, after)
    verified['config_source'] = 'automatic live Docker/startup evidence after /server_info HTTP 404'
    if evidence_dir is None:
        raise ValueError('automatic local evidence needs this run output directory')
    path = evidence_dir / 'service-config-evidence.json'
    verified['evidence_file'] = str(path)
    path.write_text(json.dumps(verified, ensure_ascii=False, indent=2) + '\n')
    return verified

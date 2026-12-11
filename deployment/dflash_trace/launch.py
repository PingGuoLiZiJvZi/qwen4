"""Host launcher: isolated explicit opt-in; does not read serving config.env."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description='离线 DFlash HC trace：独立 teacher 生成/回放，不重启在线服务。详细参数：./qwen4.sh trace collect --help')
    parser.add_argument('mode', choices=['collect', 'replay', 'verify'])
    parser.add_argument('--devices', default='8,9', help='独占的空闲物理卡，默认 8,9；不会停止占卡进程')
    parser.add_argument('--input', help='输入 JSONL')
    parser.add_argument('--output', required=True, help='数据集目录')
    parser.add_argument('--model-dir', default='/data1/apo/Qwen4-35B-A3B-Uncensored')
    parser.add_argument('--image', default='qwen4-ascend:baseline')
    parser.add_argument('--layers', default='1,19,37', help='0-based decoder block，默认 1,19,37')
    parser.add_argument('--max-model-len', type=int, default=32768)
    parser.add_argument('--chunk-tokens', type=int, default=2048)
    parser.add_argument('--max-tokens', type=int, default=4096)
    parser.add_argument('--temperature', type=float, default=0.6)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--memory-utilization', type=float, default=0.85)
    parser.add_argument('--hash-weights', action='store_true')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    image = json.loads(subprocess.check_output(
        ['sudo','-n','docker','image','inspect',args.image],text=True))[0]
    image_id = image['Id']
    if not isinstance(image_id,str) or not image_id.startswith('sha256:'):
        parser.error('Docker image inspect 未返回不可变镜像 ID')
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    cmd = ['sudo','-n','docker','run','--rm','--name','qwen4-trace-'+uuid.uuid4().hex[:10],
           '--shm-size=16g', '-v',f'{ROOT}/deployment:/deployment:ro',
           '-v',f'{output}:/trace-output', '-e','PYTHONDONTWRITEBYTECODE=1',
           '-e','QWEN4_TRACE_IMAGE_ID='+image_id,
           '-e','QWEN4_TRACE_IMAGE_REFERENCE='+args.image]
    if args.mode == 'verify':
        cmd += ['-e','PYTHONPATH=/deployment', image_id, 'python3','-u','-m','dflash_trace.verify','/trace-output']
    else:
        if not args.input or not Path(args.input).is_file():
            parser.error('collect/replay 需要 --input JSONL 文件')
        if not Path(args.model_dir).is_dir():
            parser.error('--model-dir 不存在')
        devices = args.devices.split(',')
        if not devices or any(not x.isdigit() for x in devices) or len(set(devices)) != len(devices):
            parser.error('--devices 需要不重复的物理卡号，例如 1,3')
        # Ascend can reserve an entire device namespace even with no NPU PID.
        running = subprocess.check_output(['sudo','-n','docker','ps','-q'],text=True).split()
        if running:
            owners = json.loads(subprocess.check_output(['sudo','-n','docker','inspect',*running],text=True))
            reserved = {'/dev/davinci'+x for x in devices}
            for owner in owners:
                used = {d['PathOnHost'] for d in owner['HostConfig'].get('Devices') or []}
                if reserved & used:
                    parser.error('所选卡已挂载到容器 '+owner['Name'].lstrip('/')+'；请选择其他卡或先释放该容器，采集器不会自动停止它')
        for device in devices:
            if not Path('/dev/davinci'+device).exists():
                parser.error('不存在物理卡 '+device)
            cmd += ['--device','/dev/davinci'+device]
        for device in ('davinci_manager','devmm_svm','hisi_hdc'):
            cmd += ['--device','/dev/'+device]
        for source,target in (
            ('/usr/local/Ascend/driver/lib64','/usr/local/Ascend/driver/lib64'),
            ('/usr/local/Ascend/driver/version.info','/usr/local/Ascend/driver/version.info'),
            ('/etc/ascend_install.info','/etc/ascend_install.info'),
            ('/usr/local/dcmi','/usr/local/dcmi'),
            (str(ROOT/'src'),'/workspace/src'),
            (str(Path(args.model_dir).resolve()),'/model'),
            (str(Path(args.input).resolve()),'/trace-input.jsonl'),
        ):
            cmd += ['-v',f'{source}:{target}:ro']
        for key,value in {
            'PYTHONPATH':'/deployment:/workspace/src/vllm:/workspace/src/vllm-ascend',
            'HCCL_BUFFSIZE':'512','HCCL_OP_EXPANSION_MODE':'HOST_TS',
            'PYTORCH_NPU_ALLOC_CONF':'expandable_segments:True',
            'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','OMP_PROC_BIND':'false',
            'VLLM_ENGINE_READY_TIMEOUT_S':'2400','VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS':'3000',
            'TASK_QUEUE_ENABLE':'1','VLLM_WORKER_MULTIPROC_METHOD':'spawn',
        }.items():
            cmd += ['-e',key+'='+value]
        cmd += [image_id,'python3','-u','-m','dflash_trace.runner',args.mode,
                '--input','/trace-input.jsonl','--output','/trace-output','--tp',str(len(devices))]
        for key in ('layers','max_model_len','chunk_tokens','max_tokens','temperature','seed','memory_utilization'):
            cmd += ['--'+key.replace('_','-'),str(getattr(args,key))]
        for key in ('hash_weights','resume'):
            if getattr(args,key):
                cmd.append('--'+key.replace('_','-'))
        print(f'独立 teacher，物理卡 {args.devices}；输出 {output}；在线服务不受此入口控制',flush=True)
    return subprocess.call(cmd)


if __name__ == '__main__':
    sys.exit(main())

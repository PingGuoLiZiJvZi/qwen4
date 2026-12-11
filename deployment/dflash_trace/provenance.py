"""CPU-only provenance and checked teacher trajectory envelopes."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys

from dflash_trace.records import atomic_json, digest_file


RUNTIME_DISTRIBUTIONS = ('torch', 'torch-npu', 'vllm', 'vllm-ascend',
                         'triton', 'triton-ascend', 'transformers',
                         'safetensors', 'tiktoken')
RUNTIME_FILES = (
    '/usr/local/Ascend/driver/version.info',
    '/etc/ascend_install.info',
    '/usr/local/Ascend/version.info',
    '/usr/local/Ascend/ascend-toolkit/latest/version.cfg',
    '/usr/local/Ascend/ascend-toolkit/latest/arm64-linux/ascend_toolkit_install.info',
    '/usr/local/Ascend/ascend-toolkit/latest/aarch64-linux/ascend_toolkit_install.info',
)
RUNTIME_ENVIRONMENT = ('HCCL_BUFFSIZE', 'HCCL_OP_EXPANSION_MODE',
                       'PYTORCH_NPU_ALLOC_CONF', 'OMP_NUM_THREADS',
                       'OPENBLAS_NUM_THREADS', 'OMP_PROC_BIND',
                       'TASK_QUEUE_ENABLE', 'VLLM_WORKER_MULTIPROC_METHOD')
TRAJECTORY_SCHEMA = 'qwen4-dflash-trajectory-v1'


def object_sha256(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def fsync_directory(path):
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def durable_json(path, value):
    """Commit the file and directory entry before a manifest can refer to it."""
    path = Path(path)
    atomic_json(path, value)
    fsync_directory(path.parent)
    # Sample/trajectory directories may themselves have just been created.
    if path.parent.parent != path.parent:
        fsync_directory(path.parent.parent)


def source_fingerprint(base):
    """Include Python and package-local native libraries, including subpackages."""
    base = Path(base)
    if not base.is_dir():
        raise ValueError(f'Teacher source package is missing: {base}')
    files = {}
    for path in sorted(base.rglob('*')):
        if path.is_file() and (path.suffix == '.py' or path.name.endswith('.so') or '.so.' in path.name):
            files[str(path.relative_to(base))] = digest_file(path)
    if not files:
        raise ValueError(f'Teacher source package is empty: {base}')
    return {'sha256':object_sha256(files), 'files_sha256':files}


def runtime_identity():
    versions = {}
    for name in RUNTIME_DISTRIBUTIONS:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    files = {name:digest_file(name) for name in RUNTIME_FILES if Path(name).is_file()}
    return {'docker_image_id':os.environ.get('QWEN4_TRACE_IMAGE_ID'),
            'python_version':sys.version, 'machine':platform.machine(),
            'packages':versions, 'runtime_files_sha256':files,
            'environment':{name:os.environ.get(name) for name in RUNTIME_ENVIRONMENT}}


def save_trajectory(path, record, input_sha256, teacher_fingerprint):
    envelope = {'schema':TRAJECTORY_SCHEMA, 'input_sha256':input_sha256,
                'teacher_fingerprint':teacher_fingerprint,
                'record_sha256':object_sha256(record), 'record':record}
    durable_json(path, envelope)
    return {'file':str(Path('trajectories')/Path(path).name),
            'sha256':digest_file(path), 'input_sha256':input_sha256,
            'record_sha256':envelope['record_sha256']}


def load_trajectory(path, input_sha256, teacher_fingerprint, committed=None):
    path = Path(path)
    if committed is not None:
        if (committed.get('file') != str(Path('trajectories')/path.name)
                or committed.get('input_sha256') != input_sha256
                or committed.get('sha256') != digest_file(path)):
            raise ValueError('Trajectory file differs from committed provenance')
    envelope = json.loads(path.read_text())
    if (not isinstance(envelope, dict) or envelope.get('schema') != TRAJECTORY_SCHEMA
            or envelope.get('input_sha256') != input_sha256
            or envelope.get('teacher_fingerprint') != teacher_fingerprint
            or not isinstance(envelope.get('record'), dict)
            or envelope.get('record_sha256') != object_sha256(envelope['record'])):
        raise ValueError('Trajectory input/teacher/record checksum mismatch')
    if committed is not None and committed.get('record_sha256') != envelope['record_sha256']:
        raise ValueError('Trajectory record differs from committed provenance')
    identity = {'file':str(Path('trajectories')/path.name), 'sha256':digest_file(path),
                'input_sha256':input_sha256, 'record_sha256':envelope['record_sha256']}
    return envelope['record'], identity

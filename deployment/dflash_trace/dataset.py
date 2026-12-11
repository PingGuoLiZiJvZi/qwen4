"""CPU training reader. Chunks are storage units, NOT independent documents."""
import json
from pathlib import Path
import re

from dflash_trace.records import SCHEMA, SPLITS, VOCAB_SIZE, digest_file, validate_record


_SHA256 = re.compile(r'[0-9a-f]{64}')


def _checksum(value):
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


def safe_path(root, name):
    root = Path(root).resolve()
    if not isinstance(name, str) or not name or Path(name).is_absolute():
        raise ValueError('Dataset paths must be nonempty relative paths')
    path = (root/name).resolve()
    if path == root or not path.is_relative_to(root):
        raise ValueError('Dataset path escapes root')
    return path


def load_manifest(root, require_complete=True):
    root = Path(root)
    manifest = json.loads(safe_path(root, 'manifest.json').read_text(encoding='utf-8'))
    if not isinstance(manifest, dict) or manifest.get('schema') != SCHEMA:
        raise ValueError('Unsupported dataset schema')
    if require_complete and manifest.get('state') != 'complete':
        raise ValueError('Dataset collection has not completed')
    layers = manifest.get('layer_ids')
    if (not isinstance(layers, list) or not layers
            or any(type(layer) is not int or layer not in range(40) for layer in layers)
            or layers != sorted(set(layers))):
        raise ValueError('Invalid manifest layer IDs')
    if type(manifest.get('tp')) is not int or manifest['tp'] < 1:
        raise ValueError('Invalid manifest TP size')
    samples = manifest.get('samples')
    if not isinstance(samples, list):
        raise ValueError('Manifest samples must be an array')
    seen = set()
    total = 0
    for item in samples:
        if (not isinstance(item, dict) or not _checksum(item.get('storage_id'))
                or not _checksum(item.get('record_sha256'))
                or not isinstance(item.get('sample_id'), str) or item.get('split') not in SPLITS
                or type(item.get('tokens')) is not int or item['tokens'] < 1):
            raise ValueError('Invalid manifest sample identity/count/split')
        safe_path(root, item.get('record'))
        if item['storage_id'] in seen:
            raise ValueError('Duplicate sample / possible cross-split leakage')
        seen.add(item['storage_id'])
        total += item['tokens']
    if require_complete and (type(manifest.get('total_tokens')) is not int or manifest['total_tokens'] != total):
        raise ValueError('Manifest token total mismatch')
    return manifest


def load_record(root, item, verify_hashes=True):
    path = safe_path(root, item['record'])
    if verify_hashes and digest_file(path) != item['record_sha256']:
        raise ValueError('Record checksum mismatch')
    record = json.loads(path.read_text(encoding='utf-8'))
    validate_record(record, require_identity=True)
    total = len(record['token_ids'])
    if (record['storage_id'] != item['storage_id'] or record['sample_id'] != item['sample_id']
            or record['split'] != item['split'] or type(record.get('seq_len')) is not int
            or record['seq_len'] != total or item['tokens'] != total):
        raise ValueError('Sequence/sample/split identity mismatch')
    if type(record.get('position_origin')) is not int or record['position_origin'] != 0:
        raise ValueError('Document positions must start at zero')
    chunks = record.get('chunks')
    if not isinstance(chunks, list) or not chunks:
        raise ValueError('Missing sample chunks')
    offset = 0
    files = set()
    for chunk in chunks:
        if (not isinstance(chunk, dict) or type(chunk.get('start')) is not int
                or type(chunk.get('end')) is not int or chunk['start'] != offset
                or not offset < chunk['end'] <= total
                or type(chunk.get('position_axes')) is not int or chunk['position_axes'] not in (1, 3)
                or not _checksum(chunk.get('sha256'))):
            raise ValueError('Missing, duplicated, reordered, or invalid chunk rows')
        chunk_path = safe_path(root, chunk.get('file'))
        if chunk_path in files:
            raise ValueError('Duplicate chunk payload path')
        files.add(chunk_path)
        offset = chunk['end']
    if offset != total:
        raise ValueError('Incomplete sample payload')
    return record



def validate_checks(record, expected_tp, layer_ids):
    """Require per-rank head evidence and every chunk/layer HC boundary check."""
    checks = sum(min(2, chunk['end']-chunk['start']) for chunk in record['chunks'])
    head_checks = record.get('head_roundtrip_check')
    if not isinstance(head_checks, list) or len(head_checks) != expected_tp:
        raise ValueError('Missing teacher head roundtrip evidence for TP ranks')
    ranks = []
    for check in head_checks:
        if (not isinstance(check, dict) or type(check.get('rank')) is not int
                or type(check.get('rows_checked')) is not int or check['rows_checked'] != checks
                or type(check.get('max_abs_logit_error')) not in (int, float)
                or check['max_abs_logit_error'] != 0):
            raise ValueError('Teacher head roundtrip failed')
        ranks.append(check['rank'])
    if sorted(ranks) != list(range(expected_tp)):
        raise ValueError('Missing or duplicated teacher head TP rank')
    boundary_ranks = record.get('hc_boundary_checks')
    if not isinstance(boundary_ranks, list) or len(boundary_ranks) != expected_tp:
        raise ValueError('Missing independent HC boundary evidence for TP ranks')
    boundary_checks = []
    rank_ids = []
    for item in boundary_ranks:
        if (not isinstance(item, dict) or type(item.get('rank')) is not int
                or not isinstance(item.get('checks'), list)):
            raise ValueError('Invalid HC boundary TP rank evidence')
        rank_ids.append(item['rank'])
        for check in item['checks']:
            if not isinstance(check, dict) or check.get('rank') != item['rank']:
                raise ValueError('HC boundary rank differs from enclosing TP rank')
            boundary_checks.append(check)
    if sorted(rank_ids) != list(range(expected_tp)):
        raise ValueError('Missing or duplicated HC boundary TP rank')
    chunks = {chunk['start']:chunk for chunk in record['chunks']}
    expected = {(rank, start, layer) for rank in range(expected_tp)
                for start in chunks for layer in layer_ids}
    seen = set()
    for check in boundary_checks:
        if (not isinstance(check, dict)
                or any(type(check.get(key)) is not int for key in ('rank', 'chunk_start', 'block_id'))
                or check.get('method') not in ('combine', 'combine_and_mix')
                or type(check.get('max_abs_error')) not in (int, float)
                or check['max_abs_error'] != 0):
            raise ValueError('Invalid independent HC boundary evidence')
        key = (check['rank'], check['chunk_start'], check['block_id'])
        if key not in expected or key in seen:
            raise ValueError('Unexpected or duplicated HC boundary evidence')
        chunk = chunks[check['chunk_start']]
        rows = chunk['end']-chunk['start']
        local = check.get('local_rows_checked')
        # HC can be replicated or sequence-sharded. A shard is padded to ceil(T/TP).
        candidates = [sorted({0, rows-1}), sorted({0, (rows+expected_tp-1)//expected_tp-1})]
        if (not isinstance(local, list) or any(type(row) is not int for row in local)
                or local not in candidates):
            raise ValueError('Missing first/last local HC boundary reference rows')
        seen.add(key)
    if seen != expected:
        raise ValueError('Missing HC boundary evidence for chunk/layer/TP rank')


def load_chunk(root, record, chunk, layer_count, verify_hashes=True):
    """Read safetensors only, then check the unshifted row and document contract."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file
    path = safe_path(root, chunk['file'])
    if verify_hashes and digest_file(path) != chunk['sha256']:
        raise ValueError('Feature checksum mismatch')
    start, end = chunk['start'], chunk['end']
    with safe_open(str(path), framework='pt') as handle:
        if handle.metadata() != {'schema':SCHEMA, 'token_start':str(start), 'token_end':str(end)}:
            raise ValueError('Chunk header boundary mismatch')
    data = load_file(str(path), device='cpu')
    rows = end-start
    reference_rows = sorted({0, rows-1})
    shapes = {
        'token_ids':(rows,), 'target_hc':(rows, layer_count, 4, 2048),
        'teacher_head_input':(rows, 2048), 'position_ids':(chunk['position_axes'], rows),
        'loss_mask':(rows,), 'reasoning_mask':(rows,), 'attention_mask':(rows,), 'document_ids':(rows,),
        'head_check_rows':(len(reference_rows),), 'head_check_top_ids':(len(reference_rows),),
        'head_check_top_values':(len(reference_rows),),
    }
    dtypes = {
        'token_ids':torch.int32, 'target_hc':torch.bfloat16, 'teacher_head_input':torch.bfloat16,
        'position_ids':torch.int64, 'loss_mask':torch.uint8, 'reasoning_mask':torch.uint8,
        'attention_mask':torch.uint8, 'document_ids':torch.int32, 'head_check_rows':torch.int64,
        'head_check_top_ids':torch.int64, 'head_check_top_values':torch.float32,
    }
    for key, shape in shapes.items():
        if key not in data or tuple(data[key].shape) != shape or data[key].dtype != dtypes[key]:
            raise ValueError(f'Invalid {key} shape/dtype')
    for key in ('target_hc', 'teacher_head_input', 'head_check_top_values'):
        if not torch.isfinite(data[key]).all():
            raise ValueError(f'Nonfinite {key}')
    for key in ('token_ids', 'loss_mask', 'reasoning_mask'):
        if data[key].tolist() != record[key][start:end]:
            raise ValueError(f'Token-alignment mismatch: {key}')
    expected = torch.arange(start, end, dtype=torch.int64)
    if not all(torch.equal(axis, expected) for axis in data['position_ids']):
        raise ValueError('Position mismatch / chunk positions were reset')
    if not (data['attention_mask'] == 1).all() or not (data['document_ids'] == 0).all():
        raise ValueError('Invalid attention/document boundary')
    if data['head_check_rows'].tolist() != reference_rows:
        raise ValueError('Missing head reference rows')
    if not ((data['head_check_top_ids'] >= 0) & (data['head_check_top_ids'] < VOCAB_SIZE)).all():
        raise ValueError('Invalid teacher reference vocabulary IDs')
    return data


def iter_chunks(root, split=None, verify_hashes=True):
    """Yield (record, global_start, tensors); token/head rows are UNshifted.

    loss_mask[t] refers to token_ids[t], while teacher_head_input[t] predicts
    token_ids[t+1]. Build anchors within the full record, retain chunk context,
    and never form next-token labels across record boundaries. Hash verification
    is on by default; even when disabled, structural/alignment checks still run.
    """
    if split is not None and split not in SPLITS:
        raise ValueError('split must be train, validation, or test')
    root = Path(root)
    manifest = load_manifest(root)
    for item in manifest['samples']:
        if split is not None and item['split'] != split:
            continue
        record = load_record(root, item, verify_hashes=verify_hashes)
        validate_checks(record, manifest['tp'], manifest['layer_ids'])
        for chunk in record['chunks']:
            data = load_chunk(root, record, chunk, len(manifest['layer_ids']), verify_hashes=verify_hashes)
            yield record, chunk['start'], data

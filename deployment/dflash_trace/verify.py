"""Validate token alignment, masks, positions, payloads and commit checksums."""
import argparse
import json
from pathlib import Path

from dflash_trace.dataset import load_chunk, load_manifest, load_record, validate_checks


def verify_sample(root, item, layer_count, expected_tp=None):
    root = Path(root)
    manifest = load_manifest(root, require_complete=False)
    if expected_tp is None:
        expected_tp = manifest['tp']
    if type(expected_tp) is not int or expected_tp != manifest['tp']:
        raise ValueError('Expected TP size differs from manifest')
    if type(layer_count) is not int or layer_count != len(manifest['layer_ids']):
        raise ValueError('Expected layer count differs from manifest')
    record = load_record(root, item)
    validate_checks(record, expected_tp, manifest['layer_ids'])
    for chunk in record['chunks']:
        load_chunk(root, record, chunk, layer_count)
    return len(record['token_ids']), len(record['chunks'])


def verify(root):
    root = Path(root)
    manifest = load_manifest(root)
    tokens = chunks = 0
    for item in manifest['samples']:
        count, parts = verify_sample(root, item, len(manifest['layer_ids']), manifest['tp'])
        tokens += count
        chunks += parts
    if tokens != manifest['total_tokens']:
        raise ValueError('Manifest token total mismatch')
    result = {'samples':len(manifest['samples']), 'tokens':tokens, 'chunks':chunks, 'valid':True}
    print(json.dumps(result, ensure_ascii=False))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root')
    verify(parser.parse_args().root)


if __name__ == '__main__':
    main()

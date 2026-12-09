"""Parse the latest bounded capture, or captures matching an explicit prefix."""
import argparse
import json
import os
from pathlib import Path
import re

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('prefix', nargs='?')
parser.add_argument('--owner', help='host uid:gid to own parsed capture files')
args = parser.parse_args()
root = Path(__file__).resolve().parent / 'profiles'
prefix = args.prefix
if prefix is None:
    manifests = sorted(root.glob('2*/client-results.json'))
    if not manifests:
        parser.error('no capture manifest found; run profile decode first')
    prefix = json.loads(manifests[-1].read_text())['profile_prefix']
if not re.fullmatch(r'[A-Za-z0-9_.-]+', prefix):
    parser.error('prefix may only contain letters, digits, underscores, dots and hyphens')
paths = sorted((root / 'trace').glob(prefix + '*_ascend_pt'))
if not paths:
    parser.error(f'no traces match {prefix}')
owner = tuple(map(int, args.owner.split(':'))) if args.owner else None
if owner is not None and len(owner) != 2:
    parser.error('--owner must be uid:gid')

from torch_npu.profiler.profiler import analyse

for path in paths:
    print(f'Parsing {path}', flush=True)
    analyse(str(path))
    output = path / 'ASCEND_PROFILER_OUTPUT'
    if not (output / 'kernel_details.csv').is_file():
        raise RuntimeError(f'kernel_details.csv was not produced in {path}; inspect parser logs')
    if owner is not None:
        os.chown(path, *owner)
        for child in path.rglob('*'):
            os.chown(child, *owner)
    print(f'Parsed: {output}', flush=True)

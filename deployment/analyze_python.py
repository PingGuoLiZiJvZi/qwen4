"""Summarize valid main-thread Python stack samples, without timing claims."""
import argparse
import collections
import json
from pathlib import Path
import re

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('capture', type=Path)
args = parser.parse_args()
results = []
for path in sorted(args.capture.glob('worker-*.json')):
    document = json.loads(path.read_text())
    frames = document['shared']['frames']
    main = next(profile for profile in document['profiles'] if '"MainThread"' in profile['name'])
    inclusive = collections.Counter()
    leaf = collections.Counter()
    samples = [sample for sample in main['samples'] if sample]
    for sample in samples:
        last = frames[sample[-1]]
        leaf[(last.get('file'), last['name'], last.get('line'))] += 1
        # One stack contributes once per frame location, including recursion.
        locations = {
            (frames[index].get('file'), frames[index]['name'], frames[index].get('line'))
            for index in sample
        }
        for location in locations:
            inclusive[location] += 1

    def top(counter, count=25):
        return [{'file': key[0], 'function': key[1], 'line': key[2], 'samples': value,
                 'sample_fraction': value / len(samples)} for key, value in counter.most_common(count)]

    log = path.with_suffix('.log').read_text()
    errors = re.search(r'Errors:\s*(\d+)', log)
    record = {'source': str(path), 'thread': main['name'], 'valid_main_samples': len(samples),
        'collector_errors': int(errors.group(1)) if errors else None,
        'top_leaf': top(leaf), 'top_inclusive': top(inclusive, 50),
        'limitations': 'Nonblocking Python-only samples; unreadable stacks are dropped. '
                      'Fractions are not CPU/device wall times. Nested inclusive fractions cannot be summed.'}
    results.append(record)
    print(path.name, f'{len(samples)} valid main-thread samples; errors={record["collector_errors"]}')
    for entry in record['top_leaf'][:5]:
        print(f'  {entry["sample_fraction"]:.1%} {entry["function"]} {entry["file"]}:{entry["line"]}')
(args.capture / 'python-summary.json').write_text(json.dumps(results, indent=2))

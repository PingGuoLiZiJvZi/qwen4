"""Integrate hardware HBM channels inside a recorded decode window."""
import argparse
import bisect
import collections
import json
from pathlib import Path
import sqlite3

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('directory', type=Path)
a = p.parse_args()
client = json.loads((a.directory / 'client-results.json').read_text())
events = client['sampled']['events']
times = [e['wall_ns'] for e in events]
counts = []; total = 0
for event in events:
    total += event['n']; counts.append(total)


def completed(timestamp):
    i = bisect.bisect_right(times, timestamp) - 1
    return counts[i] if i >= 0 else 0


database = next(a.directory.rglob('msprof_*.db'))
db = sqlite3.connect(database)
types = {name: key for key, name in db.execute('SELECT id,value FROM STRING_IDS') if name in ('read', 'write')}
assert set(types) == {'read', 'write'}, types
devices = [r[0] for r in db.execute('SELECT DISTINCT deviceId FROM HBM ORDER BY deviceId')]
assert devices == [0, 1], devices
result = {'database': str(database), 'method': 'right-endpoint channel bandwidth integral; trim two boundary samples', 'ranks': []}
for device in devices:
    samples = collections.defaultdict(lambda: [0, 0])
    channels = set()
    for timestamp, bandwidth, channel, kind in db.execute('SELECT timestampNs,bandwidth,hbmId,type FROM HBM WHERE deviceId=?', (device,)):
        if kind not in types.values(): continue
        samples[timestamp][0 if kind == types['read'] else 1] += bandwidth
        channels.add(channel)
    # Initial values initialize rate counters; final records can be partial bins.
    rows = sorted(samples.items())[2:-2]
    rows = [(t, rates) for t, rates in rows if times[0] < t < times[-1]]
    assert len(rows) >= 10, len(rows)
    lo, hi = rows[0][0], rows[-1][0]
    tokens = completed(hi) - completed(lo)
    assert tokens > 0
    byte_counts = [0.0, 0.0]
    for (previous, _), (timestamp, rates) in zip(rows, rows[1:]):
        for index in (0, 1):
            byte_counts[index] += rates[index] * (timestamp - previous) / 1e9
    seconds = (hi - lo) / 1e9
    record = {'logical_device': device, 'channels': len(channels), 'samples': len(rows),
        'window_wall_ns': [lo, hi], 'seconds': seconds, 'token_range': [completed(lo), completed(hi)],
        'tokens': tokens, 'read_bytes': byte_counts[0], 'write_bytes': byte_counts[1],
        'GB_per_token': sum(byte_counts) / tokens / 1e9,
        'average_GB_per_s': sum(byte_counts) / seconds / 1e9}
    result['ranks'].append(record)
    print(json.dumps(record), flush=True)
(a.directory / 'hbm-summary.json').write_text(json.dumps(result, indent=2))

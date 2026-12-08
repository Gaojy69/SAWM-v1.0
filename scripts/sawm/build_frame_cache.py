"""Index raw frames without changing any image, geometry, split, or sample order."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import pickle
import time


def convert(job):
    source, dest = map(Path, job)
    stat = source.stat()
    meta = dest.with_suffix('.json')
    if meta.exists() and dest.exists():
        d = json.loads(meta.read_text())
        if d['source_size'] == stat.st_size and d['source_mtime_ns'] == stat.st_mtime_ns and d['offsets'][-1] == dest.stat().st_size:
            return 'existing'
    data = source.read_bytes()
    frames = pickle.loads(data)
    offsets = [0]
    temporary = dest.with_suffix('.partial')
    with temporary.open('wb') as out:
        for frame in frames:
            pickle.dump(frame, out, protocol=5)
            offsets.append(out.tell())
    temporary.replace(dest)
    doc = dict(source_size=stat.st_size, source_mtime_ns=stat.st_mtime_ns,
               source_sha256=hashlib.sha256(data).hexdigest(), offsets=offsets)
    temporary = meta.with_suffix('.tmp')
    temporary.write_text(json.dumps(doc))
    temporary.replace(meta)
    return 'converted'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    jobs = []
    for split in ('trainval', 'test'):
        dst = args.output / split
        dst.mkdir(parents=True, exist_ok=True)
        jobs.extend((str(f), str(dst / (f.stem + '.frames'))) for f in sorted((args.source/split).glob('*.pkl')))
    start = time.time()
    with ProcessPoolExecutor(max_workers=4) as pool:
        for i, _ in enumerate(pool.map(convert, jobs), 1):
            if i % 50 == 0: print(f'FRAMES {i}/{len(jobs)} seconds={time.time()-start:.1f}', flush=True)
    print('FRAME_CACHE_READY',len(jobs),time.time()-start,flush=True)

if __name__ == '__main__': main()

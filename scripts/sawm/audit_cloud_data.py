"""Audit complete official train/val or test image and supervision coverage."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import time


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--split', choices=['navtrain', 'navtest'], default='navtrain')
    args = p.parse_args()
    root = args.data_root
    index_path = root / 'indexes' / f'{args.split}.json'
    index = json.loads(index_path.read_text())
    cache_name = 'train_metric_cache_v2_pruned' if args.split == 'navtrain' else 'metric_cache_v2'
    cache = root / 'Drive-JEPA-cache' / cache_name
    # Upstream CSVs contain author-machine absolute paths. Rebuild from verified
    # extracted files, retaining the original CSV outside the metadata directory.
    paths = sorted(cache.rglob('metric_cache.pkl'))
    if not paths:
        raise ValueError(f'No metric_cache.pkl files found under {cache}')
    by_token = {p.parent.name: p for p in paths}
    if len(by_token) != len(paths):
        raise ValueError('Duplicate metric cache tokens')
    metadata = cache / 'metadata'
    metadata.mkdir(exist_ok=True)
    originals = cache / 'original_metadata'
    originals.mkdir(exist_ok=True)
    for old in metadata.glob('*.csv'):
        if old.name != 'cloud_paths.csv':
            old.rename(originals / old.name)
    with (metadata / 'cloud_paths.csv').open('w') as out:
        out.write('file_name\n' + '\n'.join(map(str, paths)) + '\n')
    errors = []
    for r in index['records']:
        metric = by_token.get(r['token'])
        if metric is None:
            errors.append('metric:' + r['token'])
            continue
        if args.split == 'navtrain':
            anchor = Path(str(metric).replace('train_metric_cache_v2_pruned', 'anchors_scores_index_v2') + '.npy')
            if not anchor.is_file():
                errors.append('anchor:' + r['token'])
    images = json.loads((root / 'indexes' / f'{args.split}_images.json').read_text())
    image_bytes = 0
    for n in images:
        path = root / 'sensor_blobs' / n
        if not path.is_file() or path.stat().st_size == 0:
            errors.append('image:' + n)
        else:
            image_bytes += path.stat().st_size
    result = dict(complete=not errors, counts=index['counts'], scenes=len(index['records']),
                  index_sha256=hashlib.sha256(index_path.read_bytes()).hexdigest(),
                  images=len(images), image_bytes=image_bytes, metric_caches=len(paths),
                  errors_count=len(errors), errors=errors[:100], timestamp=time.time(),
                  scope=f'full official {args.split}; front camera including all 14 scene frames')
    report = 'training_ready.json' if args.split == 'navtrain' else 'evaluation_ready.json'
    (root / 'manifests' / report).write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    if errors:
        raise RuntimeError(f'Dataset is incomplete: {len(errors)} errors')


if __name__ == '__main__':
    main()

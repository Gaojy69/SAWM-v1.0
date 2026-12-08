"""Download original shards, retain exactly the JPEGs required by official scene indexes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path, PurePosixPath
import time
from prepare_data import DataPreparer, atomic_json


def run(args):
    split = args.split
    name = 'navtrain' if split == 'trainval' else 'navtest'
    root = Path(args.data_root)
    index = json.loads((root / 'indexes' / f'{name}.json').read_text())
    images = set(json.loads((root / 'indexes' / f'{name}_images.json').read_text()))
    wanted_logs = {r['log'] for r in index['records']}
    job = DataPreparer(args)
    mapping_asset = job.hf_asset('OpenDriveLab/OpenScene', f'openscene-v1.1/openscene_sensor_{split}_0-{199 if split == "trainval" else 31}.json')
    mapping_path = job.download(mapping_asset)
    mapping = json.loads(mapping_path.read_text())
    shards = [int(k.rsplit('_', 1)[1]) for k, logs in mapping.items() if set(logs) & wanted_logs]
    if args.shards:
        if not set(args.shards) <= set(shards):
            raise ValueError('Requested shards do not belong to the selected dataset')
        shards = sorted(set(args.shards))
    info = job.api.repo_info('OpenDriveLab/OpenScene', repo_type='dataset', files_metadata=True)
    files = {f.rfilename: f for f in info.siblings}
    from huggingface_hub import hf_hub_url
    assets = []
    for shard in sorted(shards):
        filename = f'openscene-v1.1/openscene_sensor_{split}_camera/openscene_sensor_{split}_camera_{shard}.tgz'
        f = files[filename]
        assets.append((shard, dict(repo='OpenDriveLab/OpenScene', revision=info.sha,
            filename=filename, size=f.size, sha256=f.lfs.sha256 if f.lfs else None,
            url=hf_hub_url('OpenDriveLab/OpenScene', filename, repo_type='dataset', revision=info.sha))))
    suffix = '_supplement' if args.shards else ''
    atomic_json(root / 'manifests' / f'sensor_plan_{name}{suffix}.json',
        dict(shards=shards, transfer_bytes=sum(a['size'] for _, a in assets), required_images=len(images), revision=info.sha))

    def extract(item):
        shard, asset = item
        def mapper(name):
            parts = PurePosixPath(name).parts
            if 'sensor_blobs' not in parts:
                return None
            i = parts.index('sensor_blobs')
            relative = parts[i + 1:]
            # Archive: sensor_blobs/trainval/<log>/CAM_F0/<token>.jpg;
            # metadata data_path: <log>/CAM_F0/<token>.jpg.
            if relative and relative[0] == split:
                relative = relative[1:]
            rel = '/'.join(relative)
            return 'sensor_blobs/' + rel if rel in images else None
        for attempt in range(8):
            try:
                job.extract(asset, mapper, f'selected_camera_{split}_{shard}')
                return
            except Exception as exc:
                print(f'SHARD_RETRY {shard} {attempt + 1}: {exc}', flush=True)
                if attempt == 7 or 'Insufficient space' in str(exc) or 'SHA256 mismatch' in str(exc):
                    raise
                time.sleep(60)
    print(f'SENSOR_PLAN {name}: {len(assets)} shards, {sum(a["size"] for _, a in assets)/1e9:.2f} GB network, {len(images)} retained JPEGs', flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(extract, assets))
    if args.shards:
        atomic_json(root / 'manifests' / f'sensor_supplement_{name}.json',
                    dict(complete=True, shards=shards, scope='specified shards only', timestamp=time.time()))
        print(f'SENSOR_SUPPLEMENT_COMPLETE {name}', flush=True)
        return
    missing = [n for n in images if not (root / 'sensor_blobs' / n).is_file()]
    if missing:
        raise RuntimeError(f'Missing {len(missing)} images: {missing[:3]}')
    atomic_json(root / 'manifests' / f'sensors_{name}_complete.json',
                dict(complete=True, images=len(images), scene_count=len(index['records']), timestamp=time.time()))
    print(f'SENSORS_COMPLETE {name}', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--data-root', required=True)
    p.add_argument('--staging', required=True)
    p.add_argument('--reserve-gib', type=float, default=45)
    p.add_argument('--split', choices=['trainval', 'test'], required=True)
    p.add_argument('--workers', type=int, default=3)
    p.add_argument('--shards', type=int, nargs='+', help='Optional official shards to supplement a separately verified source')
    run(p.parse_args())

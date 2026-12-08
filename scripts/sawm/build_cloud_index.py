"""Index official NAVSIM scenes without duplicating images or loading all logs in RAM."""
import argparse
import json
import pickle
from pathlib import Path
import yaml


def build(root, repo, split):
    config_root = repo / 'navsim_v2/navsim/planning/script/config'
    name = 'navtrain' if split == 'trainval' else 'navtest'
    cfg = yaml.safe_load((config_root / f'common/train_test_split/scene_filter/{name}.yaml').read_text())
    groups = yaml.safe_load((config_root / 'training/default_train_val_test_log_split.yaml').read_text())
    train_logs, val_logs = set(groups['train_logs']), set(groups['val_logs'])
    wanted = set(cfg['tokens'])
    history, future = cfg['num_history_frames'], cfg['num_future_frames']
    records, images, seen = [], set(), set()
    for n, log in enumerate(sorted(cfg['log_names'])):
        with (root / 'navsim_logs' / split / (log + '.pkl')).open('rb') as src:
            frames = pickle.load(src)
        for start in range(0, len(frames) - history - future + 1, cfg['frame_interval']):
            now = frames[start + history - 1]
            token = now['token']
            if token not in wanted or (cfg['has_route'] and not now['roadblock_ids']):
                continue
            if token in seen:
                raise ValueError(f'Duplicate scene token: {token}')
            seen.add(token)
            role = 'train' if log in train_logs else 'val' if log in val_logs else 'test'
            if split == 'trainval' and role == 'test':
                raise ValueError(f'Unassigned training log: {log}')
            records.append(dict(token=token, log=log, start=start, role=role))
            # Preserve the current sensor contract: all 4 history + 10 future frames.
            for f in frames[start:start + history + future]:
                images.add(f['cams']['CAM_F0']['data_path'])
        if n % 100 == 0:
            print(f'INDEX {name}: {n + 1}/{len(cfg["log_names"])} logs', flush=True)
    if seen != wanted:
        raise ValueError(f'Missing {len(wanted - seen)} configured tokens')
    out = root / 'indexes'
    out.mkdir(exist_ok=True)
    index = dict(split=split, official_split=name, history=history, future=future,
                 records=records, counts={r: sum(x['role'] == r for x in records) for r in ['train', 'val', 'test']})
    (out / f'{name}.json').write_text(json.dumps(index))
    (out / f'{name}_images.json').write_text(json.dumps(sorted(images)))
    print(f'INDEX_COMPLETE {name}: {index["counts"]}; unique images={len(images)}', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--split', choices=['trainval', 'test'], required=True)
    args = p.parse_args()
    build(args.data_root, Path(__file__).resolve().parents[2], args.split)

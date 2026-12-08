"""Verified, restartable NAVSIM downloads with selective safe extraction.

Archives use a bounded temporary staging directory and are removed only after
verified extraction. Published files are byte-identical to their source.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import time
import zipfile

import requests
import yaml
from huggingface_hub import HfApi, hf_hub_url

GIB = 1024**3
REPO = Path(__file__).resolve().parents[2]


def atomic_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n')
    tmp.replace(path)


def guard(path, extra, reserve):
    free = shutil.disk_usage(path).free
    if free < extra + reserve:
        raise RuntimeError(f'Insufficient space at {path}: free={free/GIB:.2f} GiB, '
                           f'next={extra/GIB:.2f}, reserve={reserve/GIB:.2f}')


def safe_path(root, name):
    rel = PurePosixPath(name)
    if rel.is_absolute() or '..' in rel.parts:
        raise ValueError(f'Unsafe archive member {name}')
    path = root.joinpath(*rel.parts)
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f'Archive member escapes destination: {name}')
    return path


def extracted_file_present(root, record):
    path = root / record['path']
    # Cloud relocation preserves the author's original CSV verbatim here.
    # Recognize that backup so a container restart does not redownload a 31 GiB
    # cache just because its runtime index now contains this machine's paths.
    if not path.is_file() and path.parent.name == 'metadata' and path.suffix == '.csv':
        path = path.parent.parent / 'original_metadata' / path.name
    return path.is_file() and path.stat().st_size == record['size']


class DataPreparer:
    def __init__(self, args):
        self.args = args
        self.root = Path(args.data_root)
        self.stage = Path(args.staging)
        self.root.mkdir(parents=True, exist_ok=True)
        self.stage.mkdir(parents=True, exist_ok=True)
        self.reserve = args.reserve_gib * GIB
        self.manifest_dir = self.root / 'manifests'
        self.manifest_dir.mkdir(exist_ok=True)
        self.api = HfApi()
        self._repo_infos = {}

    def hf_asset(self, repo, name, repo_type='dataset'):
        key = (repo, repo_type)
        if key not in self._repo_infos:
            self._repo_infos[key] = self.api.repo_info(repo, repo_type=repo_type, files_metadata=True)
        info = self._repo_infos[key]
        f = next(x for x in info.siblings if x.rfilename == name)
        sha = f.lfs.sha256 if f.lfs else None
        return dict(repo=repo, revision=info.sha, filename=name, size=f.size,
                    sha256=sha, url=hf_hub_url(repo, name, repo_type=repo_type, revision=info.sha))

    def download(self, asset):
        path = self.stage / Path(asset['filename']).name
        size = asset['size']
        have = path.stat().st_size if path.exists() else 0
        guard(self.stage, max(0, size-have), 2*GIB)
        if have > size:
            raise ValueError(f'Oversized partial archive: {path}')
        for attempt in range(5):
            have = path.stat().st_size if path.exists() else 0
            if have == size:
                break
            try:
                headers = {'Range': f'bytes={have}-'} if have else {}
                # Cache-busting avoids expired signed redirects after a resume.
                with requests.get(asset['url']+'?download=true&t='+str(int(time.time())),
                                  headers=headers, stream=True, timeout=(30, 90)) as response:
                    response.raise_for_status()
                    if have and response.status_code != 206:
                        raise RuntimeError('Server ignored Range; refusing to append')
                    if have and not response.headers.get('Content-Range', '').startswith(f'bytes {have}-'):
                        raise RuntimeError('Mismatched Content-Range')
                    with path.open('ab' if have else 'wb') as out:
                        last = time.monotonic()
                        for block in response.iter_content(4*1024**2):
                            if not block:
                                continue
                            guard(self.stage, len(block), 2*GIB)
                            out.write(block)
                            have += len(block)
                            if time.monotonic()-last > 30:
                                print(f'DOWNLOAD {path.name} {have/GIB:.2f}/{size/GIB:.2f} GiB', flush=True)
                                last = time.monotonic()
                if have != size:
                    raise RuntimeError(f'Truncated download: {have} != {size}')
                break
            except (requests.RequestException, RuntimeError) as exc:
                print(f'RETRY {attempt+1}: {exc}', flush=True)
                if attempt == 4:
                    raise
                time.sleep(min(5*(attempt+1), 20))
        digest = hashlib.sha256()
        with path.open('rb') as src:
            for block in iter(lambda: src.read(8*1024**2), b''):
                digest.update(block)
        if asset['sha256'] and digest.hexdigest() != asset['sha256']:
            raise ValueError(f'SHA256 mismatch: {path}; preserve file for inspection')
        asset['verified_sha256'] = digest.hexdigest()
        print(f'VERIFIED {path.name}', flush=True)
        return path

    def extract(self, asset, mapper, key):
        report = self.manifest_dir / (key+'.json')
        if report.exists():
            prior = json.loads(report.read_text())
            if prior.get('complete') and all(extracted_file_present(self.root, f) for f in prior['files']):
                print(f'ALREADY_COMPLETE {key}', flush=True)
                return
        archive = self.download(asset)
        records = []
        def copy(src, member_name, size):
            name = mapper(member_name)
            if name is None:
                return
            dst = safe_path(self.root, name)
            if not dst.exists() or dst.stat().st_size != size:
                guard(self.root, size, self.reserve)
                dst.parent.mkdir(parents=True, exist_ok=True)
                tmp = dst.with_suffix(dst.suffix+'.partial')
                with tmp.open('wb') as out:
                    shutil.copyfileobj(src, out, 4*1024**2)
                if tmp.stat().st_size != size:
                    raise RuntimeError(f'Extracted size mismatch: {dst}')
                tmp.replace(dst)
            records.append(dict(path=str(dst.relative_to(self.root)), size=size))
            if len(records) % 1000 == 0:
                print(f'EXTRACT {key}: {len(records)} files', flush=True)
        if archive.suffix == '.zip':
            with zipfile.ZipFile(archive) as z:
                for member in z.infolist():
                    if not member.is_dir() and mapper(member.filename) is not None:
                        with z.open(member) as src:
                            copy(src, member.filename, member.file_size)
        else:
            with tarfile.open(archive, 'r:*') as t:
                for member in t:
                    if member.isfile() and mapper(member.name) is not None:
                        with t.extractfile(member) as src:
                            copy(src, member.name, member.size)
        if not records:
            raise RuntimeError(f'No matching files extracted from {archive}')
        atomic_json(report, dict(asset=asset, files=records, complete=True,
                    extracted_bytes=sum(f['size'] for f in records), timestamp=time.time()))
        archive.unlink()
        print(f'COMPLETE {key}: {len(records)} files, {sum(f["size"] for f in records)/GIB:.3f} GiB', flush=True)

    def metadata(self, split):
        cfg = yaml.safe_load((REPO / 'navsim_v2/navsim/planning/script/config/common/'
                    f'train_test_split/scene_filter/{"navtrain" if split=="trainval" else "navtest"}.yaml').read_text())
        logs = set(cfg['log_names'])
        def mapper(name):
            p = PurePosixPath(name)
            if p.suffix == '.pkl' and p.stem in logs:
                return f'navsim_logs/{split}/{p.name}'
        self.extract(self.hf_asset('OpenDriveLab/OpenScene',
                f'openscene-v1.1/openscene_metadata_{split}.tgz'), mapper, f'metadata_{split}')

    def maps(self):
        # Official S3 endpoint was inaccessible on this server (TLS reset).
        # This public mirror is explicitly recorded, never presented as official.
        asset = self.hf_asset('pengxiang/nuplan_maps', 'nuplan-maps-v1.1.zip')
        asset['official_source'] = 'https://motional-nuplan.s3-ap-northeast-1.amazonaws.com/public/nuplan-v1.1/nuplan-maps-v1.1.zip'
        self.extract(asset, lambda n: 'maps/'+n.split('/', 1)[1]
                     if n.startswith('nuplan-maps-v1.0/') else None, 'maps')

    def cache(self, name):
        self.extract(self.hf_asset('LinhanWang/Drive-JEPA', name+'.tar'),
                     lambda n: 'Drive-JEPA-cache/'+n.lstrip('./'), name)

    def sensors(self, split, shard):
        # Full original sensor shard, front camera only. Includes future frames;
        # the current/history-only navtrain archives cannot guarantee this.
        def mapper(name):
            parts = PurePosixPath(name).parts
            if 'CAM_F0' not in parts or PurePosixPath(name).suffix.lower() not in ('.jpg', '.jpeg', '.png'):
                return None
            if 'sensor_blobs' not in parts:
                raise ValueError(f'Unexpected sensor archive layout: {name}')
            i = parts.index('sensor_blobs')
            return '/'.join(parts[i:])
        self.extract(self.hf_asset('OpenDriveLab/OpenScene',
            f'openscene-v1.1/openscene_sensor_{split}_camera/openscene_sensor_{split}_camera_{shard}.tgz'),
            mapper, f'camera_{split}_{shard}')


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--data-root', required=True)
    p.add_argument('--staging', required=True, help='Temporary archive directory with >= 8 GiB free; not final storage')
    p.add_argument('--reserve-gib', type=float, default=12)
    p.add_argument('--phase', choices=['foundation', 'metadata', 'maps', 'cache', 'sensors'], required=True)
    p.add_argument('--split', choices=['trainval', 'test'], default='trainval')
    p.add_argument('--cache-name', choices=['anchors_scores_index_v2', 'train_metric_cache_v2_pruned', 'metric_cache_v2'])
    p.add_argument('--shards', type=int, nargs='+')
    args = p.parse_args()
    job = DataPreparer(args)
    if args.phase == 'foundation':
        job.maps()
        job.metadata('test')
        job.metadata('trainval')
        job.cache('anchors_scores_index_v2')
        job.cache('metric_cache_v2')
    elif args.phase == 'metadata': job.metadata(args.split)
    elif args.phase == 'maps': job.maps()
    elif args.phase == 'cache': job.cache(args.cache_name)
    elif args.phase == 'sensors':
        for shard in args.shards:
            job.sensors(args.split, shard)


if __name__ == '__main__':
    main()

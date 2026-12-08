"""Verified third-party repack of original front-camera JPEGs; never imports mirror code/metadata."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import tarfile
import time
import zstandard
from prepare_data import DataPreparer, atomic_json, guard, safe_path

REPOSITORY = 'WeiXiCZ/navsim-trainval-full-front'
REVISION = 'a08a0aa345c0f0d0f12693c4bae8e2ad0d15d6cc'


class PartsReader(io.RawIOBase):
    def __init__(self, paths):
        self.paths = iter(paths)
        self.source = None

    def readable(self):
        return True

    def readinto(self, buffer):
        while True:
            if self.source is None:
                path = next(self.paths, None)
                if path is None:
                    return 0
                self.source = path.open('rb')
            n = self.source.readinto(buffer)
            if n:
                return n
            self.source.close()
            self.source = None

    def close(self):
        if self.source is not None:
            self.source.close()
        super().close()


def run(args):
    job = DataPreparer(args)
    root = Path(args.data_root)
    complete_report = root / 'manifests/front_mirror_images.json'
    if not args.first_part_only and complete_report.is_file():
        report = json.loads(complete_report.read_text())
        if report.get('complete') and report.get('revision') == REVISION and all(
            (root / f['path']).is_file() and (root / f['path']).stat().st_size == f['size']
            for f in report['files']
        ):
            print(f'ALREADY_COMPLETE front mirror: {report["images"]} images', flush=True)
            return
    info = job.api.repo_info(REPOSITORY, repo_type='dataset', files_metadata=True)
    if info.sha != REVISION:
        raise ValueError('Mirror revision changed; repeat inventory audit before proceeding')
    job._repo_infos[(REPOSITORY, 'dataset')] = info
    assets = [job.hf_asset(REPOSITORY, f'archives/navsim-trainval-full-front.tar.zst.part-{n:04d}') for n in range(14)]
    checksums = dict(line.split()[::-1] for line in Path(args.checksums).read_text().splitlines())
    for a in assets:
        if a['sha256'] != checksums[a['filename']]:
            raise ValueError('Published SHA256SUMS and Hugging Face LFS hash disagree')
    if args.first_part_only:
        assets = assets[:1]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        paths = list(pool.map(job.download, assets))
    required = set(json.loads((root / 'indexes/navtrain_images.json').read_text()))
    files, comparisons = [], 0
    try:
        with PartsReader(paths) as chained, zstandard.ZstdDecompressor().stream_reader(chained) as stream:
            with tarfile.open(fileobj=stream, mode='r|') as tar:
                for member in tar:
                    prefix = 'sensor_blobs/trainval_full/'
                    name = member.name.removeprefix('./')
                    if not member.isfile() or not name.startswith(prefix):
                        continue
                    rel = name.removeprefix(prefix)
                    if rel not in required:
                        continue
                    destination = safe_path(root, 'sensor_blobs/' + rel)
                    source = tar.extractfile(member)
                    payload = source.read()
                    if len(payload) != member.size:
                        raise ValueError(f'Truncated member {name}')
                    digest = hashlib.sha256(payload).hexdigest()
                    if destination.exists():
                        if hashlib.sha256(destination.read_bytes()).hexdigest() != digest:
                            raise ValueError(f'MIRROR_CONTENT_MISMATCH {rel}')
                        comparisons += 1
                    elif not args.first_part_only:
                        guard(root, member.size, args.reserve_gib * 2**30)
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        temporary = destination.with_suffix('.jpg.partial')
                        temporary.write_bytes(payload)
                        temporary.replace(destination)
                    files.append(dict(path='sensor_blobs/' + rel, size=member.size, sha256=digest))
                    if len(files) % 5000 == 0:
                        print(f'MIRROR_EXTRACT {len(files)} images; {comparisons} matching existing original JPEGs', flush=True)
    except (tarfile.ReadError, zstandard.ZstdError) as exc:
        if not args.first_part_only:
            raise
        print(f'PARTIAL_AUDIT_EOF {exc}', flush=True)
    if args.first_part_only and not comparisons:
        raise ValueError('First part contained no overlapping official images; cannot claim byte verification')
    report = dict(complete=not args.first_part_only, source=REPOSITORY, revision=REVISION,
        assets=assets, images=len(files), comparisons_matching= comparisons, files=files, timestamp=time.time(),
        scope='partial read-only audit' if args.first_part_only else 'mirror-covered required JPEGs; official supplement still required')
    atomic_json(root / 'manifests' / ('front_mirror_first_part_audit.json' if args.first_part_only else 'front_mirror_images.json'), report)
    print(f'MIRROR_DONE images={len(files)} comparisons={comparisons} partial={args.first_part_only}', flush=True)
    if not args.first_part_only:
        for path in paths:
            path.unlink()


if __name__ == '__main__':
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--data-root', required=True)
    p.add_argument('--staging', required=True)
    p.add_argument('--checksums', required=True)
    p.add_argument('--reserve-gib', type=float, default=35)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--first-part-only', action='store_true')
    run(p.parse_args())

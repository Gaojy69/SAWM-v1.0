"""Relocate upstream machine-specific CSV paths after checksum-verified extraction."""
import argparse
from pathlib import Path
p=argparse.ArgumentParser(__doc__);p.add_argument('cache',type=Path);a=p.parse_args()
paths=sorted(a.cache.rglob('metric_cache.pkl'))
if not paths:raise ValueError('No metric caches')
if len({x.parent.name for x in paths})!=len(paths):raise ValueError('Duplicate cache tokens')
metadata=a.cache/'metadata';backup=a.cache/'original_metadata';metadata.mkdir(exist_ok=True);backup.mkdir(exist_ok=True)
for f in metadata.glob('*.csv'):
 if f.name!='cloud_paths.csv':f.rename(backup/f.name)
(metadata/'cloud_paths.csv').write_text('file_name\n'+'\n'.join(map(str,paths))+'\n')
print('RELOCATED',len(paths),a.cache)

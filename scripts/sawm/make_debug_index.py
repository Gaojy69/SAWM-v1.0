"""Select a small *explicitly diagnostic* subset whose verified image shards are ready."""
import argparse,json,pickle
from pathlib import Path
p=argparse.ArgumentParser(__doc__);p.add_argument('--data-root',type=Path,required=True);p.add_argument('--per-role',type=int,default=16);a=p.parse_args()
root=a.data_root;index=json.loads((root/'indexes/navtrain.json').read_text())
verified=set()
for m in (root/'manifests').glob('selected_camera_trainval_*.json'):
 report=json.loads(m.read_text())
 if report.get('complete'):
  verified.update(row['path'].removeprefix('sensor_blobs/') for row in report['files'])
selected=[];counts={'train':0,'val':0};logs={}
for r in index['records']:
 if counts[r['role']]>=a.per_role:continue
 if r['log'] not in logs:
  with (root/'navsim_logs/trainval'/f"{r['log']}.pkl").open('rb') as f:logs={r['log']:pickle.load(f)}
 frames=logs[r['log']][r['start']:r['start']+index['history']+index['future']]
 if all(f['cams']['CAM_F0']['data_path'] in verified for f in frames):
  selected.append(r);counts[r['role']]+=1
 if min(counts.values())>=a.per_role:break
if min(counts.values())<a.per_role:raise RuntimeError(f'Not enough verified scenes yet: {counts}')
index['records']=selected;index['counts']=counts;index['scope']='diagnostic subset only, not the official full experiment'
(root/'indexes/debug.json').write_text(json.dumps(index))
print('DEBUG_INDEX_READY',counts)

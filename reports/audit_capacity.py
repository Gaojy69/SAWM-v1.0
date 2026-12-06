"""Read existing metadata only; never downloads sensor data or starts training."""
from pathlib import Path
import json,pickle,time
import yaml
from huggingface_hub import HfApi
root=Path('/home/liulk/gaojy/SAWM')
data=Path('/data/liulk/gaojy/SAWM')
configs=root/'navsim_v2/navsim/planning/script/config'
trainval=yaml.safe_load((configs/'training/default_train_val_test_log_split.yaml').read_text())
report={'scope':'metadata-only capacity audit; downloads remain paused','date':'2026-12-07','units':{'GB':10**9,'GiB':2**30}}
for split,conf in [('trainval','navtrain'),('test','navtest')]:
 cfg=yaml.safe_load((configs/f'common/train_test_split/scene_filter/{conf}.yaml').read_text())
 wanted=set(cfg['tokens']);h=cfg['num_history_frames'];nf=h+cfg['num_future_frames'];found=set();required=set();minimal=set();allframes=0;groups={}
 for j,log in enumerate(sorted(cfg['log_names'])):
  frames=pickle.load((data/f'navsim_logs/{split}'/f'{log}.pkl').open('rb'));allframes+=len(frames)
  for i in range(0,len(frames)-nf+1,cfg['frame_interval']):
   now=frames[i+h-1]
   if now['token'] not in wanted or (cfg['has_route'] and not now['roadblock_ids']):continue
   found.add(now['token'])
   role='train' if log in trainval['train_logs'] else 'val' if log in trainval['val_logs'] else 'test'
   groups[role]=groups.get(role,0)+1
   for f in frames[i:i+nf]:required.add(f['cams']['CAM_F0']['data_path'])
   steps=range(h-2,h+8) if split=='trainval' else [h-2,h-1]
   for k in steps:minimal.add(frames[i+k]['cams']['CAM_F0']['data_path'])
  if j%200==0:print(f'{split}: {j+1}/{len(cfg["log_names"])} logs',flush=True)
 report[conf]={'tokens_configured':len(wanted),'tokens_found':len(found),'missing_tokens':sorted(wanted-found),'logs':len(cfg['log_names']),'total_frames_in_logs':allframes,'unique_front_images_current_loader':len(required),'unique_front_images_only_used_by_model':len(minimal),'groups':groups}
 n=len(found)
 report[conf]['image_storage_sensitivity_decimal_GB']={str(k)+'_kB_per_JPEG':len(required)*k*1000/1e9 for k in [50,100,150,200,300]}
 report[conf]['uncompressed_cache_GiB']={k:n*v/(2**30) for k,v in [('input_images_float32',2*3*256*512*4),('future_image_pairs_float32',5*2*3*256*512*4),('input_and_future_images_float32',12*3*256*512*4),('future_features_fp16',5*1024*16*32*2),('input_and_future_images_uint8_if_code_changed',12*3*256*512)]}
api=HfApi();remote={}
for repo in ['OpenDriveLab/OpenScene','LinhanWang/Drive-JEPA']:
 info=api.repo_info(repo,repo_type='dataset',files_metadata=True)
 fs={f.rfilename:f.size for f in info.siblings}
 remote[repo]={'revision':info.sha}
 if 'OpenScene' in repo:
  for s in ['trainval','test']:
   names=[n for n in fs if n.startswith(f'openscene-v1.1/openscene_sensor_{s}_camera/') and n.endswith('.tgz')]
   remote[repo][s]={'archives':len(names),'compressed_bytes':sum(fs[n] for n in names),'largest_archive_bytes':max(fs[n] for n in names)}
 else:
  remote[repo]['assets']={n:fs[n] for n in ['train_metric_cache_v2_pruned.tar','metric_cache_v2.tar','anchors_scores_index_v2.tar']}
report['remote_asset_metadata']=remote
report['elapsed_seconds']=time.time()
out=root/'reports/dataset-capacity-audit.json';out.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)

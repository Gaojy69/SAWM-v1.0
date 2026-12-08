import json
from pathlib import Path
import time
from copy import deepcopy
import numpy as np
import torch
import cv2
import subprocess
import types
from navsim.agents.sawm_jepa.sawm_jepa_config import SAWMJEPAConfig
from navsim.agents.sawm_jepa.streaming_dataset import SAWMStreamingDataset
from navsim.agents.sawm_jepa.score_module.compute_navsim_score import get_training_score
reference = types.ModuleType('navsim.agents.sawm_jepa.score_module.reference_score')
reference.__package__ = 'navsim.agents.sawm_jepa.score_module'
source = subprocess.check_output(['git', '-C', '/home/liulk/gaojy/SAWM', 'show', 'a988876:navsim_v2/navsim/agents/sawm_jepa/score_module/compute_navsim_score.py'], text=True)
exec(compile(source, '<original-a988876>', 'exec'), reference.__dict__)
get_sub_score = reference.get_sub_score
torch.set_num_threads(2)
original_cv_threads = cv2.getNumThreads()

root=Path('/data/liulk/gaojy/SAWM')
config=SAWMJEPAConfig(enable_vlm=False)
raw=SAWMStreamingDataset(root,root/'indexes/navtrain.json','train',config)
indexed=deepcopy(config)
indexed.frame_cache_dir='/data/liulk/gaojy/SAWM-frame-cache'
fast=SAWMStreamingDataset(root,root/'indexes/navtrain.json','train',indexed)
anchors=np.load('/home/liulk/gaojy/SAWM/navsim_v2/data/8192.npy')[:,4::5]
rng=np.random.default_rng(721)
rows=[]
positives=0
for idx in np.linspace(0,len(raw)-1,8,dtype=int):
    sample={}
    cv2.setNumThreads(original_cv_threads)
    start=time.perf_counter(); old=raw[idx]; sample['raw_read_s']=time.perf_counter()-start
    cv2.setNumThreads(1)
    start=time.perf_counter(); new=fast[idx]; sample['indexed_read_s']=time.perf_counter()-start
    for a,b in zip(old,new):
        assert a.keys()==b.keys()
        for key in a:
            if torch.is_tensor(a[key]): torch.testing.assert_close(a[key],b[key],rtol=0,atol=0)
            else: assert a[key]==b[key]
    record=raw.records[idx]
    path=root/'Drive-JEPA-cache/train_metric_cache_v2_pruned'/record['log']/'unknown'/record['token']/'metric_cache.pkl'
    final=anchors[rng.choice(len(anchors),32,replace=False)]
    coarse=anchors[rng.choice(len(anchors),32,replace=False)]
    start=time.perf_counter(); fin=get_sub_score(path,final,False); ini=get_sub_score(path,coarse,False)
    sample['original_score_s']=time.perf_counter()-start
    start=time.perf_counter(); combined=get_training_score(path,final,coarse)
    sample['optimized_score_s']=time.perf_counter()-start
    for observed,expected in zip(combined,(fin[0],ini[1],ini[2],ini[3],fin[4])):
        np.testing.assert_array_equal(observed,expected)
    positives+=ini[2].sum()
    sample.update(token=record['token'],candidates=32,collision_labels=int(ini[2].sum()),area_labels=int(ini[3].sum()))
    rows.append(sample)
    print('EXACT_MATCH',json.dumps(sample),flush=True)
assert positives>0, 'Test must include nontrivial collision/TTC labels'
Path('/home/liulk/gaojy/sawm-opt-20261209/equivalence.json').write_text(json.dumps(rows,indent=2))
print('EXACT_EQUIVALENCE_PASSED',flush=True)

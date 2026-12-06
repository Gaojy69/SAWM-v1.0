"""Stage-0 offline VLM labels. JSONL input: token,image,instruction.
Review generated labels before Stage 2. Generation is OFFLINE ONLY.
"""
import argparse,json,re
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor,Qwen2_5_VLForConditionalGeneration
ATTRS=['construction','traffic_officer','emergency_vehicle','red_light','yellow_light','green_light','pedestrian_crossing','cyclist','blocked_lane','merge_conflict','yield_required','school_zone','adverse_visibility','stop_sign','no_entry','temporary_rule']
p=argparse.ArgumentParser();p.add_argument('manifest');p.add_argument('output');p.add_argument('--model',default='Qwen/Qwen2.5-VL-7B-Instruct');a=p.parse_args()
processor=AutoProcessor.from_pretrained(a.model)
model=Qwen2_5_VLForConditionalGeneration.from_pretrained(a.model,torch_dtype=torch.bfloat16,attn_implementation='sdpa').cuda().eval()
out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
for line in Path(a.manifest).read_text().splitlines():
    row=json.loads(line)
    prompt='Return only JSON with sem_attr_labels (16 binary values in this order: '+str(ATTRS)+') and semantic_intent (-1 unknown,0 straight,1 left,2 right,3 stop/yield). Do not infer unseen attributes. Navigation: '+row['instruction']
    text=processor.apply_chat_template([{'role':'user','content':[{'type':'image'},{'type':'text','text':prompt}]}],tokenize=False,add_generation_prompt=True)
    inputs=processor(text=[text],images=[Image.open(row['image']).convert('RGB')],return_tensors='pt').to('cuda')
    with torch.no_grad(): result=model.generate(**inputs,max_new_tokens=256,do_sample=False)
    answer=processor.batch_decode(result[:,inputs.input_ids.shape[1]:],skip_special_tokens=True)[0]
    record=json.loads(re.search(r'\{.*\}',answer,re.S)[0])
    attrs=np.array(record['sem_attr_labels'],dtype=np.float32);intent=int(record['semantic_intent'])
    if attrs.shape!=(16,) or not np.isin(attrs,[0,1]).all() or intent not in (-1,0,1,2,3): raise ValueError(record)
    np.savez(out/f"{row['token']}.npz",sem_attr_labels=attrs,semantic_intent=intent)
    (out/f"{row['token']}.json").write_text(json.dumps({'input':row,'response':answer,'reviewed':False},ensure_ascii=False,indent=2))

"""Download only the official encoder and Qwen model, never whole datasets."""
from pathlib import Path
from huggingface_hub import hf_hub_download,snapshot_download
root=Path(__file__).resolve().parents[2]
print('Downloading official V-JEPA encoder',flush=True)
hf_hub_download('LinhanWang/Drive-JEPA','vitl_merge_3dataset_e50.pt',repo_type='dataset',local_dir=root/'exp/Drive-JEPA-cache')
print('Downloading Qwen2.5-VL-3B-Instruct',flush=True)
snapshot_download('Qwen/Qwen2.5-VL-3B-Instruct',local_dir=root/'weights/Qwen2.5-VL-3B-Instruct',allow_patterns=['*.json','*.safetensors','*.txt','*.model','*.jinja'],max_workers=2)
print('WEIGHTS_COMPLETE',flush=True)

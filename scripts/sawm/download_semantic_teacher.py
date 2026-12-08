"""Stage-0 model assets only; semantic labels are not generated or declared reviewed here."""
from pathlib import Path
from huggingface_hub import snapshot_download
root=Path(__file__).resolve().parents[2]
snapshot_download('Qwen/Qwen2.5-VL-7B-Instruct', local_dir=root/'weights/Qwen2.5-VL-7B-Instruct',
                  allow_patterns=['*.json','*.safetensors','*.txt','*.model','*.jinja'], max_workers=2)
print('SEMANTIC_TEACHER_WEIGHTS_COMPLETE', flush=True)

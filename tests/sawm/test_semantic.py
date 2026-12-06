"""Small randomly initialized REAL Qwen architecture: no weight downloads."""
import torch
from transformers import Qwen2_5_VLConfig,Qwen2_5_VLForConditionalGeneration
from navsim.agents.sawm_jepa.semantic_encoder import SingleForwardSemanticEncoder


def test_native_qwen_prefill_lora_queries_backward():
    config=Qwen2_5_VLConfig(vocab_size=128,hidden_size=32,intermediate_size=64,num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,
        max_position_embeddings=1024,eos_token_id=2,pad_token_id=0,image_token_id=120,video_token_id=121,vision_start_token_id=122,
        rope_scaling={'type':'mrope','mrope_section':[1,1,2]},
        vision_config={'depth':1,'hidden_size':32,'intermediate_size':64,'num_heads':4,'out_hidden_size':32,'patch_size':14,'spatial_merge_size':2,'temporal_patch_size':2})
    base=Qwen2_5_VLForConditionalGeneration(config)
    model=SingleForwardSemanticEncoder(d_model=32,lora_r=2,base_model=base)
    inputs={'input_ids':torch.tensor([[122,120,123,4],[122,120,123,5]]),'attention_mask':torch.ones(2,4,dtype=torch.long), 'pixel_values':torch.randn(8,1176), 'image_grid_thw':torch.tensor([[1,2,2],[1,2,2]])}
    sem,logits=model(inputs)
    assert sem.shape==(2,8,32) and logits.shape==(2,16)
    (sem.square().mean()+logits.square().mean()).backward()
    assert model.sem_queries.grad.abs().sum()>0
    lora=[p.grad for n,p in model.named_parameters() if 'lora_' in n and p.grad is not None]
    assert sum(float(g.abs().sum()) for g in lora)>0
    model.eval()
    assert model(inputs)[1] is None

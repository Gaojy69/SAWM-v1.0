"""One Qwen2.5-VL prefill; learned suffix queries; no autoregressive generation.
Pinned to transformers 4.51.3 / peft 0.15.2. Native Qwen forward retains image
scatter and multimodal RoPE. The embedding hook replaces only query suffixes.
"""
import torch
from torch import nn


class SingleForwardSemanticEncoder(nn.Module):
    def __init__(self, model_name='Qwen/Qwen2.5-VL-3B-Instruct', d_model=256,
                 num_queries=8, num_sem_attrs=16, lora_r=16, base_model=None):
        super().__init__()
        from transformers import Qwen2_5_VLForConditionalGeneration
        from peft import LoraConfig, get_peft_model
        base = base_model if base_model is not None else Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_name, torch_dtype=torch.bfloat16, attn_implementation='sdpa')
        base.lm_head = nn.Identity()  # hidden-state encoder: do not allocate vocabulary logits
        self.vlm = get_peft_model(base, LoraConfig(r=lora_r,lora_alpha=2*lora_r,
            target_modules=['q_proj','k_proj','v_proj','o_proj'],lora_dropout=0.05,bias='none'))
        self.vlm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        self.num_queries = num_queries
        dim = self.vlm.get_input_embeddings().weight.shape[1]
        self.sem_queries = nn.Parameter(torch.randn(1,num_queries,dim)*0.02)
        self.out_proj = nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,d_model))
        self.sem_anchor_head = nn.Linear(d_model,num_sem_attrs)
        self.model_name = model_name
        self.processor = None

    def prepare_inputs(self, images, instructions):
        from transformers import AutoProcessor
        from PIL import Image
        if self.processor is None:
            self.processor = AutoProcessor.from_pretrained(self.model_name, min_pixels=224*448,max_pixels=224*448)
            self.processor.tokenizer.padding_side = 'left'
        pil = [Image.fromarray((im.detach().cpu().permute(1,2,0).clamp(0,1).numpy()*255).astype('uint8')) for im in images]
        texts = [self.processor.apply_chat_template([{'role':'user','content':[
            {'type':'image'},{'type':'text','text':str(text)}]}], tokenize=False,add_generation_prompt=True) for text in instructions]
        return dict(self.processor(text=texts,images=pil,padding=True,return_tensors='pt'))

    def forward(self, vlm_inputs):
        dev = self.sem_queries.device
        inputs = {k:v.to(dev) for k,v in vlm_inputs.items()}
        b = inputs['input_ids'].shape[0]
        # EOS is a text token for native mRoPE; its embedding is replaced below.
        suffix = inputs['input_ids'].new_full((b,self.num_queries),self.vlm.config.eos_token_id)
        inputs['input_ids'] = torch.cat([inputs['input_ids'],suffix],1)
        inputs['attention_mask'] = torch.cat([inputs['attention_mask'],torch.ones_like(suffix)],1)
        def inject_queries(module, args, embeddings):
            return torch.cat([embeddings[:,:-self.num_queries],self.sem_queries.expand(b,-1,-1).to(embeddings.dtype)],1)
        hook = self.vlm.get_input_embeddings().register_forward_hook(inject_queries)
        try:
            output = self.vlm(**inputs, use_cache=False, output_hidden_states=True,return_dict=True)
        finally:
            hook.remove()
        c_sem = self.out_proj(output.hidden_states[-1][:,-self.num_queries:].float())
        logits = self.sem_anchor_head(c_sem.mean(1)) if self.training else None
        return c_sem, logits

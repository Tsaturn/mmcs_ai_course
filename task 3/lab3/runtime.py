import time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from .common import MODEL, ROOT, REVISION


class LocalModel:
    def __init__(self, adapter=None, train=False):
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is unavailable. Do not silently train on CPU.')
        snapshot=ROOT/'models'/'models--Qwen--Qwen3-0.6B'/'snapshots'/REVISION
        cached=(snapshot/'model.safetensors').exists()
        source=str(snapshot) if cached else MODEL
        common={'cache_dir':ROOT/'models','trust_remote_code':False,'revision':REVISION,'local_files_only':cached}
        self.tokenizer=AutoTokenizer.from_pretrained(source,**common)
        self.tokenizer.pad_token=self.tokenizer.eos_token
        dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        self.model=AutoModelForCausalLM.from_pretrained(source,**common,
            device_map={'':'cuda:0'},dtype=dtype,
            quantization_config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',
                bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=dtype),attn_implementation='sdpa')
        self.model.name_or_path=MODEL
        self.model.config._commit_hash=REVISION
        if adapter:
            from peft import PeftModel
            self.model=PeftModel.from_pretrained(self.model,str(Path(adapter)))
        if not train:
            self.model.eval()

    def render(self,messages,tools=None,generation=True):
        return self.tokenizer.apply_chat_template(messages,tools=tools or None,tokenize=False,
            add_generation_prompt=generation,enable_thinking=False)

    def generate(self,messages,tools=None,max_new_tokens=160):
        prompt=self.render(messages,tools)
        inputs=self.tokenizer(prompt,return_tensors='pt').to('cuda')
        if inputs['input_ids'].shape[1]+max_new_tokens>4096:
            raise ValueError('Context exceeds local 4096-token limit; start a new dialogue.')
        started=time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():
            outputs=self.model.generate(**inputs,max_new_tokens=max_new_tokens,do_sample=False,
                use_cache=True,pad_token_id=self.tokenizer.eos_token_id)
        torch.cuda.synchronize()
        tail=outputs[0,inputs['input_ids'].shape[1]:]
        text=self.tokenizer.decode(tail,skip_special_tokens=False)
        for marker in ('<|im_end|>','<|endoftext|>'):
            text=text.replace(marker,'')
        return {'text':text,
                'input_tokens':inputs['input_ids'].shape[1],'output_tokens':len(tail),
                'seconds':time.perf_counter()-started,
                'peak_allocated_mb':torch.cuda.max_memory_allocated()/1024**2,
                'peak_reserved_mb':torch.cuda.max_memory_reserved()/1024**2}

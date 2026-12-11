"""CPU-only E5 embeddings and dynamically quantized multilingual BGE scores."""
import asyncio
import os
import time
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer
from .search_models import model_path


def quantize_cpu(model):
    quantization={torch.nn.Linear:torch.ao.quantization.default_dynamic_qconfig,
        torch.nn.Embedding:torch.ao.quantization.float_qparams_weight_only_qconfig}
    torch.ao.quantization.quantize_dynamic(model,quantization,inplace=True)
    # BERT/XLM-R expand their token-type IDs as non-contiguous views. The
    # quantized embedding kernel requires contiguous indices on Windows.
    def contiguous_indices(module,inputs):
        return tuple(x.contiguous() if isinstance(x,torch.Tensor) else x for x in inputs)
    for module in model.modules():
        if isinstance(module,torch.ao.nn.quantized.Embedding):
            module.register_forward_pre_hook(contiguous_indices)
    return model


class CPUModels:
    def __init__(self, usage_callback=None):
        self.lock=asyncio.Lock()
        self.usage_callback=usage_callback
        self.loaded=False
        self.batch_size=max(1,min(16,int(os.getenv('LOCAL_SEARCH_BATCH','8'))))
        self.last_metrics={}

    def _load(self):
        started=time.perf_counter()
        torch.set_num_threads(max(1,min(4,int(os.getenv('LOCAL_CPU_THREADS','2')))))
        self.embed_tokenizer=AutoTokenizer.from_pretrained(model_path('embedding'),local_files_only=True)
        self.encoder=AutoModel.from_pretrained(model_path('embedding'),local_files_only=True,
            trust_remote_code=False).to('cpu').eval()
        self.rank_tokenizer=AutoTokenizer.from_pretrained(model_path('reranker'),local_files_only=True)
        self.ranker=AutoModelForSequenceClassification.from_pretrained(model_path('reranker'),
            local_files_only=True,trust_remote_code=False).to('cpu').eval()
        # Compress both large vocabulary tables and linear layers. Embeddings
        # use row-wise weight-only UINT8; Linear uses dynamic INT8. inplace
        # avoids a full second copy on a 16 GB laptop. Outputs remain floats.
        for model in (self.encoder,self.ranker):
            quantize_cpu(model)
        def storage_mib(model):
            size=sum(p.numel()*p.element_size() for p in model.parameters())
            for module in model.modules():
                # Estimate packed storage from shapes instead of unpacking
                # another large vocabulary tensor solely for diagnostics.
                if isinstance(module,torch.ao.nn.quantized.Embedding):
                    size+=module.num_embeddings*module.embedding_dim+module.num_embeddings*8
                elif isinstance(module,torch.ao.nn.quantized.dynamic.Linear):
                    size+=module.in_features*module.out_features+module.out_features*4+16
            return round(size/1024**2,1)
        self.load_metrics={'device':'cpu','seconds':round(time.perf_counter()-started,3),
            'estimated_embedding_weight_storage_mib':storage_mib(self.encoder),
            'estimated_reranker_weight_storage_mib':storage_mib(self.ranker),
            'quantization':'dynamic INT8 Linear + rowwise UINT8 Embedding'}
        self.loaded=True

    async def work(self, function, *args):
        async with self.lock:
            # Keep the lock until the worker finishes, even after cancellation.
            # This bounds simultaneous CPU batches and their working memory.
            def operation():
                if not self.loaded: self._load()
                with torch.inference_mode(): return function(*args)
            task=asyncio.create_task(asyncio.to_thread(operation))
            try: return await asyncio.shield(task)
            except asyncio.CancelledError:
                await task
                raise

    def _encode(self, texts, prefix):
        vectors=[]
        for start in range(0,len(texts),self.batch_size):
            batch=self.embed_tokenizer([prefix+t for t in texts[start:start+self.batch_size]],
                padding=True,truncation=True,max_length=256,return_tensors='pt')
            if self.usage_callback:
                self.usage_callback('embedding',int(batch['attention_mask'].sum()),0)
            hidden=self.encoder(**batch).last_hidden_state
            mask=batch['attention_mask'].unsqueeze(-1).bool()
            pooled=hidden.masked_fill(~mask,0).sum(1)/mask.sum(1).clamp(min=1)
            vectors.extend(F.normalize(pooled,p=2,dim=1).tolist())
        return vectors

    async def documents(self,texts):
        return await self.work(self._encode,texts,'passage: ')

    async def queries(self,texts):
        return await self.work(self._encode,texts,'query: ')

    def _scores(self,query,documents):
        scores=[]
        started=time.perf_counter()
        # Bound the query separately so a long dialogue cannot leave no room
        # for the candidate or make only_second truncation fail.
        query=self.rank_tokenizer.decode(self.rank_tokenizer(query,truncation=True,
            max_length=128,add_special_tokens=False)['input_ids'],skip_special_tokens=True)
        for start in range(0,len(documents),self.batch_size):
            chunk=documents[start:start+self.batch_size]
            batch=self.rank_tokenizer([query]*len(chunk),chunk,padding=True,
                truncation='only_second',max_length=256,return_tensors='pt')
            if self.usage_callback:
                self.usage_callback('reranker',int(batch['attention_mask'].sum()),0)
            scores.extend(self.ranker(**batch).logits.flatten().tolist())
        self.last_metrics={'pairs':len(documents),'seconds':round(time.perf_counter()-started,3),
                           'device':'cpu','batch_size':self.batch_size}
        return scores

    async def scores(self,query,documents):
        return await self.work(self._scores,query,documents)

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path
from dataclasses import replace
from lab3 import local_search
from lab3.common import ROOT
from app.config import Settings


class FakeCPU:
    last_metrics={}
    async def documents(self,texts): return [[1.0,0.0] for _ in texts]
    async def queries(self,texts): return [[1.0,0.0] for _ in texts]
    async def scores(self,query,texts):
        return [5.0 if 'Аптека' in text or 'аптека' in text else -5.0 for text in texts]


def test_search_without_any_cloud_client_and_only_visible_catalog(tmp_path,monkeypatch):
    import app.search
    def forbidden(*args,**kwargs): raise AssertionError('Cloud API client must not be constructed')
    monkeypatch.setattr(app.search,'AsyncOpenAI',forbidden)
    monkeypatch.setattr(local_search,'ROOT',tmp_path)
    async def check():
        search=local_search.LocalSearchService(Settings(api_key=''),FakeCPU())
        try:
            rows=await search.search('Найди аптеки',kind='pharmacy')
            assert rows and all(p['kind']=='pharmacy' for p in rows)
            assert all(p['name'] and p['street'] for p in search.index_places)
            info=await search.db_call(search.client.get_collection,collection_name=search.collection)
            assert info.points_count==len(search.places)==1434
            assert search.collection.startswith('local_e5_')
        finally: await search.close()
    asyncio.run(check())


def test_ranker_does_not_fill_limit_with_negative_candidates():
    async def check():
        reranker=local_search.LocalReranker(FakeCPU())
        candidates=[{'id':'a','name':'Аптека','kind_label':'Аптека','kind':'pharmacy'},
                    {'id':'b','name':'Почта','kind_label':'Почта','kind':'post_office'}]
        selected=await reranker('лекарства',candidates,'',4)
        assert [p['id'] for p in selected]==['a']
        assert await reranker('лекарства',candidates[1:],'',4)==[]
    asyncio.run(check())


def test_runtime_blocks_external_dns_in_a_fresh_process():
    code='''from lab3.offline_guard import block_external_network
import socket
block_external_network()
socket.getaddrinfo("127.0.0.1",8004)
try: socket.getaddrinfo("api.openai.com",443)
except OSError: print("blocked")
else: raise AssertionError("external DNS allowed")
'''
    result=subprocess.run([sys.executable,'-c',code],cwd=ROOT,capture_output=True,text=True)
    assert result.returncode==0 and result.stdout.strip()=='blocked'


def test_quantized_bert_handles_expanded_token_type_indices_without_download():
    import torch
    from transformers import BertConfig,BertModel
    from lab3.local_models import quantize_cpu
    model=BertModel(BertConfig(vocab_size=32,hidden_size=16,num_hidden_layers=1,
        num_attention_heads=2,intermediate_size=32,max_position_embeddings=32)).eval()
    quantize_cpu(model)
    with torch.inference_mode():
        output=model(input_ids=torch.tensor([[1,2,3],[4,5,6]])).last_hidden_state
    assert output.shape==(2,3,16) and torch.isfinite(output).all()

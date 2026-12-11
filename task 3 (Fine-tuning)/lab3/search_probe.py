"""Recorded development probes, with actual local model scores and timings."""
import asyncio
import argparse
import json
import os
import time
import psutil

os.environ['PYTHON_DOTENV_DISABLED']='1'
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
from .offline_guard import block_external_network, blocked_hosts
block_external_network()
from .local_search import LocalSearchService
from .common import ROOT,write_json
from app.config import Settings


async def main(name):
    path=ROOT/'results'/f'{name}.json'
    if path.exists(): raise FileExistsError('Choose a new probe name; existing results are preserved')
    search=LocalSearchService(Settings(api_key=''))
    results=[]
    try:
        started=time.perf_counter()
        await search.initialize()
        print(f'Index ready in {time.perf_counter()-started:.1f} s',flush=True)
        for query,kind,name in [
            ('Какие аптеки есть в Ростове','pharmacy',''),
            ('Где можно поесть хачапури','food',''),
            ('Где находится ресторан Причал','restaurant','Причал'),
            ('Где купить корм для кошки','',''),
            ('Где можно взять велосипед напрокат','','')]:
            started=time.perf_counter()
            rows=await search.search(query,kind=kind,name=name)
            row={'query':query,'seconds':round(time.perf_counter()-started,3),
                'minimum_score':search.reranker.minimum_score,'score_window':search.reranker.score_window,
                'places':[{k:p.get(k) for k in ('id','name','kind','cuisine','relevance_basis')} for p in rows],
                'ranker_top':search.reranker.last_scores[:12],
                'ram_rss_mib':round(psutil.Process().memory_info().rss/1024**2,1)}
            results.append(row)
            write_json(path,results)
            print(json.dumps(row,ensure_ascii=False),flush=True)
        assert not blocked_hosts,blocked_hosts
    finally: await search.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--name',default='local-search-dev')
    asyncio.run(main(parser.parse_args().name))

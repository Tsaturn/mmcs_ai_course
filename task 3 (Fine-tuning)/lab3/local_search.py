"""Local search adapter for the unchanged MVP interfaces; no cloud API client."""
import asyncio
import hashlib
import json
import logging
from pathlib import Path
from qdrant_client import QdrantClient, models
from .common import ROOT, PROJECT
from .local_models import CPUModels
from .search_models import MODELS

# The MVP sources/data are reused without modifying that assignment.
import sys
if str(PROJECT) not in sys.path: sys.path.insert(0,str(PROJECT))
from app.search import SearchService, normalized_name
from app.catalog import present
from app.metrics import record_usage

log=logging.getLogger(__name__)


def document(place):
    parts=[f"{place['name']} — {place['kind_label'].lower()} в Ростове-на-Дону"]
    if place.get('street'): parts.append('Адрес: '+place['street'])
    if place.get('cuisine') and place['cuisine']!=place['kind_label']:
        parts.append('Кухня: '+place['cuisine'])
    if place.get('description'): parts.append(place['description'])
    if place.get('features'): parts.append('Особенности: '+', '.join(place['features']))
    if place.get('hours') and 'не указан' not in place['hours'].lower():
        parts.append('Часы работы: '+place['hours'])
    return '. '.join(parts)


class LocalReranker:
    # Logit thresholds are retrieval heuristics, not probabilities or evidence.
    minimum_score=-1.5
    score_window=2.0

    def __init__(self, models, exact_names=()):
        self.models=models
        self.exact_names=set(exact_names)
        self.last_scores=[]

    async def __call__(self,query,candidates,name,limit):
        if name and normalized_name(name) in self.exact_names:
            self.last_scores=[]
            return []  # SearchService already returns all exact matches.
        # Bound CPU latency and working memory; vector retrieval already returns
        # 64 nearest candidates. Representatives outside it have no score.
        candidates=sorted(candidates,key=lambda p:p.get('score',-1),reverse=True)[:64]
        texts=[p['name'] if name else document(p) for p in candidates]
        scores=await self.models.scores(name or query,texts)
        ranked=sorted(zip(candidates,scores,strict=True),key=lambda x:x[1],reverse=True)
        self.last_scores=[{'id':p['id'],'name':p['name'],'kind':p['kind'],'score':round(s,4)} for p,s in ranked]
        if not ranked: return []
        cutoff=max(self.minimum_score,ranked[0][1]-self.score_window)
        selected=[]
        for p,score in ranked:
            if score<cutoff: continue
            facts=[p['kind_label']]
            if p.get('cuisine') and p['cuisine']!=p['kind_label']: facts.append('кухня: '+p['cuisine'])
            selected.append({'id':p['id'],'name_related':bool(name),
                'basis':'; '.join(facts),'relevance_score':round(score,4)})
            if len(selected)>=limit: break
        return selected


class LocalSearchService(SearchService):
    def __init__(self, settings, cpu_models=None):
        self.settings=settings
        source=json.loads((PROJECT/'data/places.json').read_text(encoding='utf-8'))
        self.index_places=[p for row in source if (p:=present(row)) is not None]
        self.places=self.index_places
        self.visible_point_ids=list(range(len(self.places)))
        self.by_id={p['id']:p for p in self.places}
        self.models=cpu_models or CPUModels(usage_callback=record_usage)
        self.reranker=LocalReranker(self.models,(normalized_name(p['name']) for p in self.places))
        signature={'embedding':MODELS['embedding'],
                   'format':'russian-document-v2; E5 prefix; normalized mean; max256; cpu-int8-linear-uint8-embedding-v1',
                   'places':[{'id':p['id'],'text':document(p)} for p in self.places]}
        fingerprint=hashlib.sha256(json.dumps(signature,ensure_ascii=False,sort_keys=True).encode()).hexdigest()[:16]
        self.collection='local_e5_'+fingerprint
        path=ROOT/'.runtime'/'local-search'/'qdrant'
        path.parent.mkdir(parents=True,exist_ok=True)
        self.client=QdrantClient(path=str(path),force_disable_check_same_thread=True)
        self.ready=False
        self.error=False
        self._index_lock=asyncio.Lock()
        self._db_lock=asyncio.Lock()

    async def embed(self,texts):
        return await self.models.queries(texts)

    async def initialize(self):
        async with self._index_lock:
            if self.ready: return
            try:
                exists=await self.db_call(self.client.collection_exists,collection_name=self.collection)
                if exists:
                    info=await self.db_call(self.client.get_collection,collection_name=self.collection)
                    if info.points_count==len(self.places):
                        self.ready=True
                        return
                for start in range(0,len(self.places),64):
                    ids=list(range(start,min(start+64,len(self.places))))
                    stored=await self.db_call(self.client.retrieve,collection_name=self.collection,ids=ids,
                        with_payload=False,with_vectors=False) if exists else []
                    have={p.id for p in stored}
                    missing=[i for i in ids if i not in have]
                    if not missing: continue
                    vectors=await self.models.documents([document(self.places[i]) for i in missing])
                    if not exists:
                        await self.db_call(self.client.create_collection,collection_name=self.collection,
                            vectors_config=models.VectorParams(size=len(vectors[0]),distance=models.Distance.COSINE))
                        exists=True
                    await self.db_call(self.client.upsert,collection_name=self.collection,wait=True,
                        points=[models.PointStruct(id=i,vector=v,payload=self.places[i]) for i,v in zip(missing,vectors,strict=True)])
                    log.info('Local index: %d/%d',start+len(ids),len(self.places))
                self.ready=True
                self.error=False
            except Exception:
                self.error=True
                log.exception('Local index initialization failed')
                raise

    async def close(self):
        await self.db_call(self.client.close)

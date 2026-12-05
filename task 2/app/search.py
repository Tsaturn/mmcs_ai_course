"""Async embeddings + persistent Qdrant; local CPU operations never block ASGI."""
import asyncio
import hashlib
import json
import logging
import re
from pathlib import Path
from openai import AsyncOpenAI
from qdrant_client import QdrantClient, models
from .config import ROOT
from .catalog import present
from .rerank import SemanticReranker, validate_selection
from .metrics import record_usage

logger = logging.getLogger(__name__)
FOOD_KINDS = {'restaurant','cafe','fast_food','bar','pub','food_court','ice_cream'}

def cuisine_matches(place, cuisine):
    requested = cuisine.casefold().strip()
    return requested in {c.strip().casefold() for c in re.split(r'[,;]',place.get('cuisine') or '')} or requested in {
        c.strip().casefold() for c in (place.get('cuisine_raw') or '').split(';')}

def normalized_name(value):
    return ' '.join(re.findall(r'[\w]+',value.casefold().replace('ё','е')))

def infer_kind(query):
    for pattern,kind in ((r'ресторан','restaurant'),(r'кофейн|кафе','cafe'),
                         (r'\bаптек','pharmacy'),(r'почт','post_office'),(r'парикмахер','hairdresser')):
        if re.search(pattern,query.casefold()):
            return kind
    return ''

class SearchService:
    def __init__(self, settings, embedder=None, reranker=None):
        self.settings = settings
        self.index_places = json.loads((ROOT / "data" / "places.json").read_text(encoding="utf-8"))
        self.places = [result for p in self.index_places if (result := present(p)) is not None]
        self.visible_point_ids = [i for i,p in enumerate(self.index_places) if present(p) is not None]
        self.by_id = {p["id"]:p for p in self.places}
        self.client = QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_key or None) if settings.qdrant_url else QdrantClient(path=str(settings.runtime / "qdrant"),force_disable_check_same_thread=True)
        self.api = AsyncOpenAI(api_key=settings.api_key or "not-configured",base_url=settings.base_url,timeout=30,max_retries=1)
        self.embedder = embedder
        self.reranker = reranker or SemanticReranker(self.api,settings.model)
        fingerprint = hashlib.sha256((settings.embedding_model+json.dumps(self.index_places,ensure_ascii=False)).encode()).hexdigest()[:16]
        self.collection = "places_" + fingerprint
        self.ready = False
        self.error = False
        self._index_lock = asyncio.Lock()
        self._db_lock = asyncio.Lock()

    async def embed(self, texts):
        if self.embedder:
            return await self.embedder(texts)
        if not self.settings.api_key:
            raise RuntimeError("OPENAI_API_KEY is not configured")
        response = await self.api.embeddings.create(model=self.settings.embedding_model, input=texts)
        record_usage('embedding', response.usage.prompt_tokens)
        return [item.embedding for item in sorted(response.data,key=lambda x:x.index)]

    async def db_call(self, function, **kwargs):
        async with self._db_lock:
            operation = asyncio.create_task(asyncio.to_thread(function, **kwargs))
            try:
                return await asyncio.shield(operation)
            except asyncio.CancelledError:
                # Cancellation cannot stop a worker thread. Keep the lock until
                # it finishes, especially before closing SQLite-backed Qdrant.
                await operation
                raise

    async def initialize(self):
        async with self._index_lock:
            if self.ready:
                return
            try:
                exists = await self.db_call(self.client.collection_exists, collection_name=self.collection)
                if exists:
                    info = await self.db_call(self.client.get_collection, collection_name=self.collection)
                    if info.points_count == len(self.index_places):
                        self.ready = True
                        self.error = False
                        return
                # Bound API request size and resume incomplete builds after restart.
                for start in range(0,len(self.index_places),128):
                    batch = self.index_places[start:start+128]
                    ids = list(range(start,start+len(batch)))
                    if exists:
                        stored = await self.db_call(self.client.retrieve,collection_name=self.collection,ids=ids,with_payload=False,with_vectors=False)
                        present = {point.id for point in stored}
                        missing = [(i,p) for i,p in zip(ids,batch) if i not in present]
                    else:
                        missing = list(zip(ids,batch))
                    if not missing:
                        continue
                    texts = [f"{p['name']}. {p['description']}. {p['street']}" for _,p in missing]
                    vectors = await self.embed(texts)
                    if not exists:
                        await self.db_call(self.client.create_collection,collection_name=self.collection,
                                           vectors_config=models.VectorParams(size=len(vectors[0]),distance=models.Distance.COSINE))
                        exists = True
                    await self.db_call(self.client.upsert,collection_name=self.collection,
                                       points=[models.PointStruct(id=i,vector=v,payload=p) for (i,p),v in zip(missing,vectors,strict=True)],wait=True)
                self.ready = True
                self.error = False
            except Exception:
                self.error = True
                logger.exception("Vector index initialization failed")
                raise

    async def search(self, query, limit=4, max_price=0, cuisine="", kind="", name="", intent_query=""):
        await self.initialize()
        kind = kind or infer_kind(query)
        # Model-generated type labels are hints, not proof that the catalog has
        # such an OSM code. An unknown label must not force a false empty result;
        # let the semantic judge evaluate the original request across candidates.
        known_kinds={p['kind'] for p in self.places}
        if kind!='food' and kind not in known_kinds:
            kind=infer_kind(query)
        allowed = FOOD_KINDS if kind=='food' or (name and kind in FOOD_KINDS) else {kind} if kind else None
        eligible = [i for i in self.visible_point_ids if (not allowed or self.index_places[i]['kind'] in allowed)
                    and (not cuisine or cuisine_matches(self.by_id[self.index_places[i]['id']],cuisine))
                    and (not max_price or isinstance(self.by_id[self.index_places[i]['id']].get('price'),(int,float))
                         and self.by_id[self.index_places[i]['id']]['price']<=max_price)]
        if not eligible:
            return []
        vector = (await self.embed([name or query]))[0]
        conditions = [models.HasIdCondition(has_id=eligible)]
        if max_price > 0:
            conditions.append(models.FieldCondition(key="price",range=models.Range(lte=max_price)))
        result = await self.db_call(self.client.query_points,collection_name=self.collection,query=vector,
                                    query_filter=models.Filter(must=conditions) if conditions else None,
                                    limit=64,with_payload=True)
        rows = [{**self.by_id[point.payload['id']],"score":round(point.score,4),"match_type":"semantic"} for point in result.points if point.payload['id'] in self.by_id]
        # A small typed catalog can be checked in full. For broad searches add
        # representatives of different types/cuisines so the vector top cannot
        # be dominated by one chain of near-identical records.
        pool={p['id']:p for p in rows}
        representatives={}
        for i in eligible:
            p=self.by_id[self.index_places[i]['id']]
            group=(p['kind'],p.get('cuisine_raw') or '')
            representatives.setdefault(group,p)
        extra=[self.by_id[self.index_places[i]['id']] for i in eligible] if len(eligible)<=160 else list(representatives.values())[:64]
        for p in extra:
            pool.setdefault(p['id'],{**p,'match_type':'semantic'})
        exact=[p for p in pool.values() if name and normalized_name(p['name'])==normalized_name(name)]
        # Always include exact names even outside the initial retrieval pool.
        for i in eligible:
            p=self.by_id[self.index_places[i]['id']]
            if name and normalized_name(p['name'])==normalized_name(name) and p['id'] not in {x['id'] for x in exact}:
                exact.append(p)
        limit=max(1,min(6,limit))
        exact_ids={p['id'] for p in exact}
        candidates=[p for p in pool.values() if p['id'] not in exact_ids]
        selected=[]
        if candidates and len(exact)<limit:
            intent=(f'Исходный вопрос пользователя: {intent_query}\nПоисковая формулировка с контекстом: {query}'
                    if intent_query else query)
            ranked=await self.reranker(intent,candidates,name,limit-len(exact))
            selected=validate_selection(ranked,candidates,limit-len(exact))
        output=[{**p,'match_type':'exact_name'} for p in exact[:limit]]
        for selection in selected:
            p=pool[selection['id']]
            output.append({**p,'match_type':'related_name' if name and selection['name_related'] else 'semantic',
                           'relevance_basis':selection['basis']})
        return [{**p,'requested_kind':kind,'kind_matches':not kind or kind=='food' or p['kind']==kind} for p in output]

    async def close(self):
        await self.api.close()
        await self.db_call(self.client.close)

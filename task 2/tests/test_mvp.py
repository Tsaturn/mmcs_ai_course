"""Offline integration tests: actual ADK runner, SQLite and Qdrant; model/embeddings replaced."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import sqlite3
import time

import pytest
from fastapi.testclient import TestClient
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_response import LlmResponse
from google.genai import types
from app.config import Settings
from app.main import create_app
from app.agent import AgentService, CODE_REQUEST
from app.search import SearchService, infer_kind
from app.store import Store
from app.metrics import observe, record_usage, cost


def test_veterinary_pharmacy_does_not_force_human_pharmacy_filter():
    assert infer_kind('купить корм для кота: зоомагазин, ветаптека') == ''
    assert infer_kind('аптеки Ростова') == 'pharmacy'


@pytest.mark.parametrize('question',[
    'написать пример кода для поиска мест в Ростове',
    'Напиши код для поиска аптек',
    'Покажи пример SQL-запроса для поиска мест',
    'Write Python code to find restaurants in Rostov',
])
def test_code_requests_rejected_before_model(client, monkeypatch, question):
    register(client)
    def forbidden(*args, **kwargs):
        raise AssertionError('The model must not be called for a code request')
    monkeypatch.setattr(client.app.state.agent.runner, 'run_async', forbidden)
    chat_id = chat(client)
    _, events = ask(client, chat_id, question)
    assert next(data for event,data in events if event=='done')['ok']
    answer = next(data['text'] for event,data in events if event=='answer')
    assert 'Написание кода не входит' in answer and '```' not in answer
    assert not any(event=='places' for event,_ in events)
    assert client.get(f'/api/chats/{chat_id}').json()['messages'][-1]['content']==answer


@pytest.mark.parametrize('question',[
    'Найди курсы программирования в Ростове',
    'Где научиться писать код?',
    'Где находится кафе Код?',
    'Что ты умеешь?',
])
def test_programming_related_places_are_not_blocked(question):
    assert not CODE_REQUEST.search(question)


def test_feedback_ownership_history_and_admin_stats(client, settings):
    settings.admin_emails = ('admin@example.com',)
    assert client.get('/api/admin/stats').status_code == 401
    register(client)
    assert client.get('/api/admin/stats').status_code == 403
    chat_id = chat(client)
    _, events = ask(client, chat_id)
    done = next(data for event,data in events if event=='done')
    message_id = done['message_id']
    assert done['ok'] and message_id
    url = f'/api/messages/{message_id}/feedback'
    assert client.put(url,json={'rating':-1,'reason':'not_relevant'}).status_code == 200
    assert client.put(url,json={'rating':1}).status_code == 200
    history = client.get(f'/api/chats/{chat_id}').json()['messages']
    assert history[-1]['feedback'] == {'rating':1,'reason':''}
    assert client.put(url,json={'rating':0}).status_code == 422
    assert client.put(url,json={'rating':1,'reason':'wrong_address'}).status_code == 422
    assert client.put(f"/api/messages/{history[0]['id']}/feedback",json={'rating':1}).status_code == 404
    client.post('/api/auth/logout')
    register(client,'admin@example.com')
    assert client.get('/api/auth/me').json()['is_admin'] is True
    assert client.put(url,json={'rating':-1}).status_code == 404
    stats = client.get('/api/admin/stats').json()
    assert stats['questions']==1 and stats['completed']==1 and stats['positive']==1
    assert stats['negative']==0 and stats['median_ms'] is not None
    assert stats['feedback'][0]['turn_id']==done['turn_id']
    assert client.get('/api/admin/stats?days=0').status_code == 422
    assert client.get('/api/admin/stats?days=91').status_code == 422


@pytest.mark.asyncio
async def test_statistics_denominators_percentiles_and_persistence(tmp_path):
    store = Store(tmp_path/'stats.db')
    await store.initialize()
    now = time.time()
    for i,(status,duration,empty,price) in enumerate([
        ('complete',100,0,1.0),('complete',200,1,None),
        ('complete',300,None,2.0),('complete',400,None,None),
        ('error',9000,None,None),('interrupted',10000,None,None)]):
        await store.record_turn({'id':str(i),'message_id':None,'user_id':'test',
            'started':now,'duration_ms':duration,'status':status,'empty_result':empty,
            'usage':[{'component':'reranker','input':10,'output':2}], 'cost_rub':price})
    reopened = Store(tmp_path/'stats.db')
    stats = await reopened.statistics(7)
    assert stats['questions']==6 and stats['errors']==1 and stats['interrupted']==1
    assert stats['error_rate']==pytest.approx(1/6)
    assert stats['searches']==2 and stats['empty_rate']==.5
    assert stats['median_ms']==250 and stats['p95_ms']==400
    assert stats['cost_rub']==3 and stats['costed_turns']==2
    assert stats['usage']['reranker']=={'input_tokens':60,'output_tokens':12}


@pytest.mark.asyncio
async def test_accounting_isolated_and_includes_all_components(settings):
    settings.input_price,settings.output_price,settings.embedding_price=10,20,1
    async def turn(identifier):
        with observe(identifier) as metrics:
            record_usage('agent',100,10)
            await asyncio.sleep(.01)
            record_usage('reranker',200,20)
            record_usage('embedding',50)
        return metrics
    a,b = await asyncio.gather(turn('a'),turn('b'))
    assert len(a['usage'])==len(b['usage'])==3
    assert a['usage'] is not b['usage']
    assert cost(a['usage'],settings)==pytest.approx(.00365)
    settings.embedding_price=0
    assert cost(a['usage'],settings) is None
    assert cost([],settings) is None
from app.catalog import present, russian_hours
from app.rerank import validate_selection

async def test_reranker(query,candidates,name,limit):
    # Transport/context tests replace the external judge, not production logic.
    return [{'id':p['id'],'name_related':bool(name),'basis':'Тестовое основание'} for p in candidates[:limit]]
test_reranker.__test__=False

async def embeddings(texts):
    # Small deterministic test vectors; production always uses real model embeddings.
    return [[1.0 if any(w in t.lower() for w in ('пельмен','хинкал','гёдза','равиоли')) else 0.1,
             1.0 if 'веган' in t.lower() else 0.05,
             1.0 if 'коф' in t.lower() else 0.05, 0.1] for t in texts]

class TestModel(BaseLlm):
    __test__ = False
    model: str = "offline-test-model"

    async def generate_content_async(self,llm_request,stream=False):
        await asyncio.sleep(.05)
        last = llm_request.contents[-1]
        if any(p.function_response for p in (last.parts or [])):
            response=next(p.function_response for p in last.parts if p.function_response)
            if response.name=='describe_capabilities':
                yield LlmResponse(content=types.Content(role='model',parts=[types.Part(text=json.dumps(response.response,ensure_ascii=False))]))
                return
            count = sum(bool(c.parts and any(p.text for p in c.parts) and c.role=='user') for c in llm_request.contents)
            yield LlmResponse(content=types.Content(role="model",parts=[types.Part(text=f"Нашёл подходящие места. Сообщений пользователя в контексте: {count}.")]))
        else:
            query = " ".join(p.text for p in last.parts if p.text)
            name='describe_capabilities' if query=='Что ты умеешь?' else 'semantic_search'
            args={} if name=='describe_capabilities' else {"query":query,"limit":3}
            call=types.Content(role="model",parts=[types.Part(function_call=types.FunctionCall(name=name,args=args))])
            if stream:
                yield LlmResponse(content=call,partial=True)
            yield LlmResponse(content=call)

@pytest.fixture
def settings(tmp_path):
    return Settings(runtime=tmp_path,api_key="test-key",turn_timeout=15)

def build_app(settings):
    def small_catalog(s):
        service=SearchService(s,embedder=embeddings,reranker=test_reranker)
        # Auth/context tests need real OSM records, not 8860 repeated insertions.
        service.index_places=service.index_places[:80]
        service.places=[p for raw in service.index_places if (p:=present(raw)) is not None]
        service.visible_point_ids=[i for i,p in enumerate(service.index_places) if present(p) is not None]
        service.by_id={p['id']:p for p in service.places}
        return service
    return create_app(settings,search_factory=small_catalog,
                      agent_factory=lambda s,search: AgentService(s,search,model=TestModel()))

@pytest.fixture
def client(settings):
    with TestClient(build_app(settings)) as client:
        yield client

def register(client,email="one@example.com"):
    response=client.post('/api/auth/register',json={"name":"Аня","email":email,"password":"correct-horse-42"})
    assert response.status_code==201,response.text
    return response.json()

def chat(client):
    response=client.post('/api/chats')
    assert response.status_code==201
    return response.json()['id']

def ask(client,chat_id,text="Хочу пельмени"):
    response=client.post(f'/api/chats/{chat_id}/messages',json={"text":text})
    assert response.status_code==200,response.text
    events=[]
    for block in response.text.split('\n\n'):
        lines=block.splitlines()
        event=next((x[7:] for x in lines if x.startswith('event: ')),None)
        payload=next((x[6:] for x in lines if x.startswith('data: ')),None)
        if event and payload: events.append((event,json.loads(payload)))
    return response,events

def test_authentication_and_revocation(client,settings):
    assert client.get('/api/chats').status_code==401
    register(client)
    assert client.get('/api/auth/me').json()['name']=='Аня'
    assert 'HttpOnly' in client.cookies.jar._cookies['testserver.local']['/']['mesto_session']._rest
    stored=sqlite3.connect(settings.runtime/'app.db').execute('SELECT password FROM users').fetchone()[0]
    assert 'correct-horse-42' not in stored and stored.startswith('scrypt$')
    token=client.cookies.get('mesto_session')
    client.post('/api/auth/logout')
    assert client.get('/api/chats').status_code==401
    client.cookies.set('mesto_session',token)
    assert client.get('/api/chats').status_code==401
    assert client.post('/api/auth/login',json={"email":"one@example.com","password":"wrong-password"}).status_code==401
    assert client.post('/api/auth/login',json={"email":"one@example.com","password":"correct-horse-42"}).status_code==200

def test_user_ownership(client):
    register(client)
    first=chat(client)
    client.post('/api/auth/logout')
    register(client,'two@example.com')
    assert client.get('/api/chats').json()['chats']==[]
    assert client.get('/api/chats/'+first).status_code==404
    assert client.delete('/api/chats/'+first).status_code==404
    assert client.post(f'/api/chats/{first}/messages',json={"text":"hello"}).status_code==404

def test_sse_tool_cards_and_context(client):
    register(client)
    identifier=chat(client)
    response,events=ask(client,identifier)
    assert 'text/event-stream' in response.headers['content-type']
    assert {'meta','status','places','answer','done'} <= {name for name,_ in events}
    assert not any(name=='error' for name,_ in events),events
    assert events[-1][1]['ok']
    assert sum(name=='status' and data.get('stage')=='tool' for name,data in events)==1
    assert next(data for event,data in events if event=='places')['places']
    assert all('search_note' not in p for event,data in events if event=='places' for p in data['places'])
    _,followup=ask(client,identifier,'А что подешевле?')
    answer=next(data['text'] for name,data in followup if name=='answer')
    assert 'контексте: 2' in answer
    history=client.get('/api/chats/'+identifier).json()['messages']
    assert len(history)==4 and history[-1]['cards']

def test_capabilities_tool_runs_through_adk(client):
    register(client)
    _,events=ask(client,chat(client),'Что ты умеешь?')
    assert events[-1][1]['ok']
    tools=[data['tool'] for name,data in events if name=='status' and data.get('stage')=='tool']
    assert tools==['describe_capabilities']
    assert not any(name=='places' for name,_ in events)
    answer=next(data['text'] for name,data in events if name=='answer')
    assert 'ближайшие места' in answer and 'Меню, цены и рейтинги неизвестны' in answer

def test_context_survives_restart(settings):
    with TestClient(build_app(settings)) as c:
        register(c)
        identifier=chat(c)
        ask(c,identifier)
    with TestClient(build_app(settings)) as c:
        c.post('/api/auth/login',json={"email":"one@example.com","password":"correct-horse-42"})
        assert len(c.get('/api/chats/'+identifier).json()['messages'])==2
        _,events=ask(c,identifier,'Продолжим тот же поиск')
        assert 'контексте: 2' in next(data['text'] for event,data in events if event=='answer')

def test_csrf_validation_and_static(client):
    assert client.post('/api/auth/register',headers={'Origin':'https://other.example'},json={}).status_code==403
    assert client.get('/').status_code==200
    assert "frame-ancestors 'none'" in client.get('/').headers['content-security-policy']
    assert client.get('/static/app.js').status_code==200
    register(client)
    identifier=chat(client)
    assert client.post(f'/api/chats/{identifier}/messages',json={'text':'   '}).status_code==422

def test_concurrent_same_chat_is_rejected(client):
    register(client)
    identifier=chat(client)
    def request(_):
        return client.post(f'/api/chats/{identifier}/messages',json={'text':'Пельмени'}).status_code
    with ThreadPoolExecutor(max_workers=2) as pool:
        statuses=list(pool.map(request,range(2)))
    assert sorted(statuses)==[200,409]
    assert len(client.get('/api/chats/'+identifier).json()['messages'])==2

def test_two_users_can_search_concurrently(client):
    register(client)
    first=chat(client)
    token_one=client.cookies.get('mesto_session')
    client.post('/api/auth/logout')
    # Log in again to issue a fresh first-user session, then create the second user.
    client.post('/api/auth/login',json={"email":"one@example.com","password":"correct-horse-42"})
    token_one=client.cookies.get('mesto_session')
    register(client,'parallel@example.com')
    second=chat(client)
    token_two=client.cookies.get('mesto_session')
    def request(pair):
        identifier,token=pair
        return client.post(f'/api/chats/{identifier}/messages',headers={'Cookie':'mesto_session='+token},json={'text':'Пельмени'})
    with ThreadPoolExecutor(max_workers=2) as pool:
        responses=list(pool.map(request,[(first,token_one),(second,token_two)]))
    assert all(r.status_code==200 and 'event: answer' in r.text and 'контексте: 1' in r.text for r in responses)
    assert client.get('/api/chats/'+first).status_code==404

def test_failed_turn_is_recorded_and_releases_chat(client,monkeypatch):
    register(client)
    identifier=chat(client)
    original=client.app.state.agent.stream
    async def fail(*args):
        yield {'event':'status','data':{'text':'Поиск начат','stage':'context'}}
        raise RuntimeError('simulated provider outage')
    monkeypatch.setattr(client.app.state.agent,'stream',fail)
    _,events=ask(client,identifier)
    assert any(event=='error' for event,_ in events) and not events[-1][1]['ok']
    assert client.get('/api/chats/'+identifier).json()['messages'][-1]['status']=='error'
    monkeypatch.setattr(client.app.state.agent,'stream',original)
    _,events=ask(client,identifier)
    assert events[-1][1]['ok']

def test_new_search_results_replace_previous_cards(client,monkeypatch):
    register(client)
    identifier=chat(client)
    first,second=client.app.state.search.places[:2]
    async def two_searches(*args):
        yield {'event':'places','data':{'places':[first],'replace':True}}
        yield {'event':'places','data':{'places':[second],'replace':True}}
        yield {'event':'answer','data':{'text':'Уточнённые результаты'}}
    monkeypatch.setattr(client.app.state.agent,'stream',two_searches)
    _,events=ask(client,identifier)
    assert events[-1][1]['ok']
    saved=client.get('/api/chats/'+identifier).json()['messages'][-1]['cards']
    assert [p['id'] for p in saved]==[second['id']]

@pytest.mark.asyncio
async def test_real_qdrant_filters_and_persistence(settings):
    settings.runtime.mkdir(exist_ok=True)
    service=SearchService(settings,embedder=embeddings,reranker=test_reranker)
    assert len(service.index_places)==8860
    assert len(service.places)==1434
    service.index_places=service.index_places[:256]
    service.places=[p for raw in service.index_places if (p:=present(raw)) is not None]
    service.by_id={p['id']:p for p in service.places}
    service.visible_point_ids=[i for i,p in enumerate(service.index_places) if present(p) is not None]
    try:
        rows=await service.search('пельмени',limit=6,max_price=800)
        assert not rows  # OSM has no prices: unknown must not pass a strict budget.
        cafes=await service.search('кофе',cuisine='Кафе')
        assert cafes and all(p['cuisine']=='Кафе' for p in cafes)
        assert all(p['name'] and 'без названия' not in p['name'] and p['street']!='Адрес не указан' for p in cafes)
        assert all(p['source_url'].startswith('https://www.openstreetmap.org/') for p in cafes)
        assert service.ready
    finally: await service.close()
    async def forbidden(_): raise AssertionError('Index should be reused')
    service=SearchService(settings,embedder=forbidden)
    service.index_places=service.index_places[:256]
    try:
        await service.initialize()
        assert service.ready
    finally: await service.close()

def test_catalog_completeness_and_russian_labels():
    raw={'name':'Ника','street':'Пушкинская улица 1','kind':'hairdresser','kind_label':'hairdresser',
         'category':'shop','cuisine':'hairdresser','description':'hairdresser. hairdresser'}
    result=present(raw)
    assert result['kind_label']==result['cuisine']=='Парикмахерская'
    assert result['description']==''
    assert present({**raw,'name':'hairdresser (без названия)'}) is None
    assert present({**raw,'street':'Адрес в снимке не указан'}) is None
    assert present({**raw,'name':''}) is None
    assert present({**raw,'street':''}) is None

@pytest.mark.parametrize('value,expected',[
    ('Mo-Su 09:00-21:00','Пн-Вс 09:00-21:00'),
    ('Mo-Fr 08:00-20:00; Sa,Su 10:00-18:00','Пн-Пт 08:00-20:00; Сб,Вс 10:00-18:00'),
    ('We,Th 09:00-13:00,14:00-18:00; PH off','Ср,Чт 09:00-13:00,14:00-18:00; Праздники выходной'),
    ('24/7','24/7'),(None,None),
])
def test_russian_opening_hours(value,expected):
    assert russian_hours(value)==expected

@pytest.mark.asyncio
async def test_named_food_search_does_not_return_post_offices(settings):
    settings.runtime.mkdir(exist_ok=True)
    service=SearchService(settings,embedder=embeddings,reranker=test_reranker)
    raw=service.index_places
    service.index_places=[p for p in raw if present(p) and p['name'] in ('Причал','Пирс') and p['kind'] in ('restaurant','cafe')]
    service.index_places.append(next(p for p in raw if present(p) and p['kind']=='post_office'))
    service.visible_point_ids=list(range(len(service.index_places)))
    try:
        rows=await service.search('где находится ресторан причал',kind='restaurant',name='Причал')
        assert [p['name'] for p in rows[:2]]==['Причал','Пирс']
        assert rows[0]['match_type']=='exact_name' and rows[0]['kind']=='cafe' and not rows[0]['kind_matches']
        assert rows[1]['match_type']=='related_name' and rows[1]['kind']=='restaurant'
        assert all(p['kind'] in ('restaurant','cafe') for p in rows)
        strict=await service.search('найди ресторан')
        assert strict and all(p['kind']=='restaurant' for p in strict)
    finally:
        await service.close()

@pytest.mark.asyncio
async def test_relevance_selection_is_not_padded_with_rejected_candidates(settings):
    settings.runtime.mkdir(exist_ok=True)
    service=SearchService(settings,embedder=embeddings,reranker=test_reranker)
    raw=service.index_places
    georgian=next(p for p in raw if present(p) and 'georgian' in (p.get('cuisine_raw') or ''))
    burgers=next(p for p in raw if present(p) and p.get('cuisine_raw')=='burger')
    service.index_places=[burgers,georgian]
    service.visible_point_ids=[0,1]
    async def judge(query,candidates,name,limit):
        assert {p['id'] for p in candidates}=={burgers['id'],georgian['id']}
        return [{'id':georgian['id'],'name_related':False,'basis':'Указана грузинская кухня'}]
    service.reranker=judge
    try:
        rows=await service.search('Произвольный запрос без правил и словарей',kind='food')
        assert [p['id'] for p in rows]==[georgian['id']]
        rows=await service.search('Произвольный запрос без правил и словарей',kind='unknown_model_label')
        assert [p['id'] for p in rows]==[georgian['id']]
        async def reject_all(*args): return []
        service.reranker=reject_all
        assert await service.search('Ничего подходящего',kind='food')==[]
        async def fail(*args): raise RuntimeError('judge unavailable')
        service.reranker=fail
        with pytest.raises(RuntimeError,match='judge unavailable'):
            await service.search('Не возвращай неотобранные результаты',kind='food')
        service.reranker=test_reranker
        # A multi-cuisine venue must pass a single-cuisine filter too.
        rows=await service.search('грузинская кухня',kind='food',cuisine='Грузинская')
        assert [p['id'] for p in rows]==[georgian['id']]
        rows=await service.search('кафе',cuisine='Несуществующая кухня')
        assert rows==[]
    finally:
        await service.close()

def test_relevance_result_cannot_invent_ids_or_duplicate_places():
    selected=[{'id':'made-up','name_related':False,'basis':'Выдумано'},
              {'id':'known','name_related':False,'basis':'Есть нужные сведения'},
              {'id':'known','name_related':False,'basis':'Повтор'}]
    assert validate_selection(selected,[{'id':'known'}],4)==[selected[1]]

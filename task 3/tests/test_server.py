import json
from fastapi.testclient import TestClient
from lab3.server import create_app, prepare


class FakeModel:
    def __init__(self,adapter): pass
    def generate(self,messages,tools,limit):
        return {'text':'<tool_call>{"name":"count_places","arguments":{"kind":"pharmacy"}}</tool_call>',
                'input_tokens':100,'output_tokens':20}


def test_local_protocol_preserves_model_tool_calls_and_usage():
    with TestClient(create_app(model_factory=FakeModel)) as client:
        request={'model':'qwen3-local','messages':[{'role':'user','content':'Сколько аптек?'}]}
        data=client.post('/v1/chat/completions',json=request).json()
        assert data['usage']['total_tokens']==120
        choice=data['choices'][0]
        assert choice['finish_reason']=='tool_calls'
        assert choice['message']['tool_calls'][0]['function']['name']=='count_places'
        assert json.loads(choice['message']['tool_calls'][0]['function']['arguments'])=={'kind':'pharmacy'}
        response=client.post('/v1/chat/completions',json={**request,'stream':True})
        assert 'text/event-stream' in response.headers['content-type']
        assert '"finish_reason": "tool_calls"' in response.text
        assert 'data: [DONE]' in response.text


def test_compaction_keeps_identifiers_facts_and_constraints():
    messages,_=prepare([{'role':'tool','content':json.dumps({'places':[{
        'id':'x','name':'Место','street':'Улица 1','source_url':'url','hours':'09:00–18:00',
        'lat':47.2,'lon':39.7,'relevance_basis':'Основание','search_note':'Тип отличается'}],
        'notice':'Меню неизвестно'})}],[])
    data=json.loads(messages[0]['content'])
    assert data['places'][0]['id']=='x' and data['places'][0]['street']=='Улица 1'
    assert 'source_url' not in data['places'][0]
    assert data['notice']=='Меню неизвестно' and data['places'][0]['search_note']=='Тип отличается'

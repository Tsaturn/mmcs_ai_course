import ast
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent / 'task 2'
MODEL = 'Qwen/Qwen3-0.6B'
REVISION = 'c1899de289a04d12100db370d81485cdf75e47ca'


def instruction():
    tree = ast.parse((PROJECT/'app/agent.py').read_text(encoding='utf-8'))
    return next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign)
                and any(isinstance(t,ast.Name) and t.id=='INSTRUCTION' for t in n.targets))


def spec(name, description, properties, required):
    return {'type':'function','function':{'name':name,'description':description,
        'parameters':{'type':'object','properties':properties,'required':required,'additionalProperties':False}}}


TOOLS = [
    spec('semantic_search','Поиск мест по смыслу, категории и названию. Не для подсчёта.',
         {'query':{'type':'string'},'kind':{'type':'string'},'name':{'type':'string'},
          'cuisine':{'type':'string'},'max_price':{'type':'integer'},'limit':{'type':'integer','minimum':1,'maximum':6}},['query']),
    spec('count_places','Количество доступных мест. Не выдаёт список.',
         {'kind':{'type':'string'},'cuisine':{'type':'string'}},[]),
    spec('get_place_details','Подробности по ID из предыдущего результата. Не придумывай ID.',
         {'place_id':{'type':'string'}},['place_id']),
    spec('nearest_places','Ближайшие места к указанным координатам. Расстояние по прямой.',
         {'lat':{'type':'number'},'lon':{'type':'number'},'limit':{'type':'integer','minimum':1,'maximum':6}},['lat','lon']),
    spec('describe_capabilities','Что умеет помощник, ограничения и примеры вопросов.',{},[]),
]


def call(name, arguments, call_id='call_1'):
    return {'role':'assistant','content':None,'tool_calls':[{'id':call_id,'type':'function',
        'function':{'name':name,'arguments':json.dumps(arguments,ensure_ascii=False)}}]}


def parse_output(text):
    """Parse actual model calls; never infer a tool from the user's question."""
    clean = re.sub(r'<think>.*?</think>', '', text, flags=re.S).strip()
    calls=[]
    for raw in re.findall(r'<tool_call>\s*(.*?)\s*</tool_call>',clean,re.S):
        data=json.loads(raw)
        if not isinstance(data,dict) or not isinstance(data.get('name'),str) or not isinstance(data.get('arguments'),dict):
            raise ValueError('Malformed tool call')
        calls.append({'id':f'call_{len(calls)+1}','type':'function','function':{
            'name':data['name'],'arguments':json.dumps(data['arguments'],ensure_ascii=False)}})
    if '<tool_call>' in clean and not calls:
        raise ValueError('Incomplete tool call')
    content=re.sub(r'<tool_call>.*?</tool_call>','',clean,flags=re.S).strip()
    return content,calls


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


def write_json(path, value):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def supervised_tail(labels):
    first=next(i for i,value in enumerate(labels) if value!=-100)
    if first<1:
        raise ValueError('A prompt token must precede the supervised answer')
    # Include the previous position: its logits predict the first answer token.
    tail=labels[first-1:]
    return len(tail),tail

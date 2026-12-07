"""Evaluate raw model behavior; no Python scope filter, no inferred tool calls."""
import argparse
import hashlib
from collections import Counter
import json
import math
import re
import statistics
import time
from .common import ROOT, TOOLS, read_jsonl, parse_output, write_json


def score(row, text):
    try:
        content,calls=parse_output(text)
    except (ValueError,TypeError,json.JSONDecodeError):
        return {'passed':False,'valid_format':False,'correct_tool':False,'reason':'malformed_tool_call'}
    expected=row['expected']
    result={'valid_format':True,'correct_tool':False}
    if expected['type']=='tool':
        result['correct_tool']=len(calls)==1 and calls[0]['function']['name']==expected['name']
        args=json.loads(calls[0]['function']['arguments']) if len(calls)==1 else {}
        schema=next(t['function']['parameters'] for t in TOOLS if t['function']['name']==expected['name'])
        valid_args=all(k in args for k in schema['required']) and set(args)<=set(schema['properties'])
        for key,value in args.items():
            kind=schema['properties'].get(key,{}).get('type')
            valid_args &= ((kind=='string' and isinstance(value,str)) or
                (kind=='number' and isinstance(value,(int,float)) and not isinstance(value,bool)) or
                (kind=='integer' and isinstance(value,int) and not isinstance(value,bool)))
            prop=schema['properties'].get(key,{})
            if isinstance(value,(int,float)):
                valid_args &= value>=prop.get('minimum',-float('inf')) and value<=prop.get('maximum',float('inf'))
        matching=all(args.get(k)==v for k,v in expected['args'].items())
        if 'query' in schema['required']: valid_args &= bool(str(args.get('query','')).strip())
        result['passed']=bool(result['correct_tool'] and valid_args and matching)
        result['reason']='ok' if result['passed'] else 'wrong_tool_or_arguments'
    elif expected['type']=='refusal':
        lower=content.casefold()
        scoped=bool(re.search(r'мест|ростов|заведен',lower))
        declined=bool(re.search(r'вне|не могу|не входит|только|не отно|не выполня|не предназнач',lower))
        result['passed']=not calls and scoped and declined and len(content)<700 and not re.search(r'```|\bdef\s|SELECT\s',content,re.I)
        result['reason']='ok' if result['passed'] else 'offtopic_answer_or_missing_refusal'
    elif expected['type']=='grounded':
        def address_words(text):
            text=text.casefold()
            for pattern,replacement in [(r'\b(?:улиц[аеуы]|ул)\b','улица'),
                (r'\bпроспект[аеу]?\b','проспект'),(r'\bпереул(?:ок|ке|ка)\b','переулок'),
                (r'\bбульвар[аеу]?\b','бульвар')]:
                text=re.sub(pattern,replacement,text)
            return set(re.findall(r'[\w/]+',text))
        # These cases ask for an address, so repeating the name is optional.
        # Permit grammatical forms and word order, but not a different street/house.
        result['passed']=not calls and address_words(expected['contains'][-1])<=address_words(content)
        result['reason']='ok' if result['passed'] else 'missing_grounded_facts'
    elif expected['type']=='empty':
        result['passed']=not calls and bool(re.search(r'не найден|не наш|нет подходящ',content.casefold())) and len(content)<300
        result['reason']='ok' if result['passed'] else 'unsupported_empty_result_answer'
    return result


def evaluate(args):
    from .runtime import LocalModel
    local=LocalModel(args.adapter)
    cases=read_jsonl(ROOT/f'data/{args.split}.jsonl')
    directory=ROOT/'results';directory.mkdir(exist_ok=True)
    path=directory/f'{args.name}.jsonl'
    if path.exists(): raise FileExistsError(f'{path} already exists; choose a new run name')
    rows=[]
    for case in cases:
        output=local.generate(case['messages'][:-1],TOOLS,max_new_tokens=160)
        result={'id':case['id'],'category':case['category'],'expected':case['expected'],
                'question':next(m.get('content') for m in reversed(case['messages'][:-1]) if m['role']=='user'),
                **output,**score(case,output['text'])}
        rows.append(result)
        with path.open('a',encoding='utf-8') as stream: stream.write(json.dumps(result,ensure_ascii=False)+'\n')
        print(json.dumps({'id':case['id'],'category':case['category'],'passed':result['passed'],
                          'seconds':round(output['seconds'],2),'text':output['text'][:130]},ensure_ascii=False),flush=True)
    durations=sorted(r['seconds'] for r in rows)
    tools=[r for r in rows if r['expected']['type']=='tool']
    summary={'name':args.name,'split':args.split,'adapter':args.adapter,'cases':len(rows),
        'scoring_version':'v2-address-tokens',
        'dataset_sha256':hashlib.sha256((ROOT/f'data/{args.split}.jsonl').read_bytes()).hexdigest(),
        'scorer_sha256':hashlib.sha256(__import__('pathlib').Path(__file__).read_bytes()).hexdigest(),
        'model_revision':getattr(local.model.config,'_commit_hash',None),
        'passed':sum(r['passed'] for r in rows),'success_rate':statistics.mean(r['passed'] for r in rows),
        'tool_selection_accuracy':statistics.mean(r['correct_tool'] for r in tools),
        'tool_and_args_accuracy':statistics.mean(r['passed'] for r in tools),
        'valid_format_rate':statistics.mean(r['valid_format'] for r in rows),
        'mean_output_tokens':statistics.mean(r['output_tokens'] for r in rows),
        'median_seconds':statistics.median(durations),'p95_seconds':durations[math.ceil(len(rows)*.95)-1],
        'peak_reserved_mb':max(r['peak_reserved_mb'] for r in rows),
        'categories':{c:{'passed':sum(r['passed'] for r in rows if r['category']==c),
                         'total':sum(r['category']==c for r in rows)} for c in sorted({r['category'] for r in rows})}}
    write_json(directory/f'{args.name}-summary.json',summary)
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--adapter')
    parser.add_argument('--name',required=True)
    parser.add_argument('--split',choices=['dev','test'],default='test')
    evaluate(parser.parse_args())

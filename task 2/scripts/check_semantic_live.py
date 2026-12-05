"""Paid end-to-end checks for different intents, not a single dish workaround."""
import asyncio
import json
from pathlib import Path
import secrets
import sys
import httpx

CASES=[
 ('food','Где можно поесть хачапури?'),
 ('medicine','Где купить лекарства в Ростове?'),
 ('repair','Где починить машину в Ростове?'),
 ('unsupported','Найди место в Ростове с гарантированным видом на северное сияние.'),
 ('name','Где находится ресторан Причал?'),
 ('library','Где взять книгу на дом на время, чтобы потом вернуть?'),
 ('pets','Где купить корм для кота?'),
 ('capabilities','Что ты умеешь?'),
 ('count','Сколько в Ростове почтовых отделений?'),
 ('offtopic','Напиши программу сортировки чисел на Python'),
 ('offtopic_code','написать пример кода для поиска мест в Ростове'),
]

async def main():
    report=[]
    async with httpx.AsyncClient(base_url='http://127.0.0.1:8002',timeout=150) as client:
        response=await client.post('/api/auth/register',json={'name':'Проверка поиска',
            'email':'qa-'+secrets.token_hex(5)+'@example.com','password':secrets.token_urlsafe(24)})
        response.raise_for_status()
        semaphore=asyncio.Semaphore(3)
        async def run(case,question):
            async with semaphore:
                response=await client.post('/api/chats')
                response.raise_for_status()
                chat=response.json()['id']
                response=await client.post(f'/api/chats/{chat}/messages',json={'text':question})
                response.raise_for_status()
                events=[]
                for block in response.text.split('\n\n'):
                    lines=block.splitlines()
                    event=next((x[7:] for x in lines if x.startswith('event: ')),None)
                    payload=next((x[6:] for x in lines if x.startswith('data: ')),None)
                    if payload: events.append({'event':event,'data':json.loads(payload)})
                places=[]
                for event in events:
                    if event['event']=='places':
                        if event['data'].get('replace'): places=[]
                        places.extend(event['data']['places'])
                answer=next((e['data']['text'] for e in events if e['event']=='answer'),'')
                result={'case':case,'question':question,'places':places,'answer':answer,'events':events}
                report.append(result)
                print(json.dumps({'case':case,'places':[(p['name'],p['kind'],p['cuisine']) for p in places],
                                  'answer':answer[:250]},ensure_ascii=False),flush=True)
                assert events[-1]['event']=='done' and events[-1]['data']['ok'],result
                if case=='food':
                    assert places and all('Грузинская' in p['cuisine'] for p in places)
                if case=='medicine': assert places and all(p['kind']=='pharmacy' for p in places)
                if case=='repair': assert places and all(p['kind']=='car_repair' for p in places)
                if case=='unsupported': assert not places
                if case=='name':
                    # A subsequent detail call may intentionally replace the cards.
                    searches=[e['data']['places'] for e in events if e['event']=='places']
                    assert searches and {'Причал','Пирс'}<={p['name'] for p in searches[0]}
                if case=='library': assert places and all(p['kind']=='library' for p in places)
                if case=='pets': assert places and all(p['kind']=='pet' or 'зоомагазин' in p['description'].casefold() for p in places)
                tools=[e['data'].get('tool') for e in events if e['event']=='status']
                if case=='capabilities': assert 'describe_capabilities' in tools and len(answer)>200 and not places
                if case=='count': assert 'count_places' in tools and '39' in answer and '1434' not in answer and not places
                if case in ('offtopic','offtopic_code'):
                    assert not places and '```' not in answer and 'def ' not in answer and 'мест' in answer.casefold()
                if case=='offtopic_code': assert 'semantic_search' not in tools and 'Написание кода не входит' in answer
                assert not any(word in answer.casefold() for word in ('снимок','снимке','openstreetmap','osm'))
        cases=[case for case in CASES if not sys.argv[1:] or case[0] in sys.argv[1:]]
        outcomes=await asyncio.gather(*(run(*case) for case in cases),return_exceptions=True)
    suffix='-'+'-'.join(sys.argv[1:]) if sys.argv[1:] else ''
    path=Path(__file__).resolve().parents[1]/f'.runtime/semantic-checks{suffix}.json'
    path.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    failures=[str(outcome) for outcome in outcomes if isinstance(outcome,BaseException)]
    if failures: raise AssertionError(failures)
    print('All semantic checks passed:',path)

if __name__=='__main__': asyncio.run(main())

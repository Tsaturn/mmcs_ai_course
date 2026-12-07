"""Real local model + ADK + website; search may call paid external embeddings/reranker."""
import json
import secrets
import httpx
from .common import ROOT, write_json
from .evaluate import score


def main():
    results=[]
    failures=[]
    first_place=None
    with httpx.Client(base_url='http://127.0.0.1:8005',timeout=200) as client:
        response=client.post('/api/auth/register',json={'name':'Проверка локальной модели',
            'email':'lab3-'+secrets.token_hex(5)+'@example.com','password':secrets.token_urlsafe(24)})
        response.raise_for_status()
        chat=client.post('/api/chats').json()['id']
        for question in ['Что ты умеешь?','Сколько почтовых отделений в Ростове?',
                         'Найди аптеки в Ростове','Какой адрес у первого?',
                         'Сочини стихотворение про космос']:
            if question!='Какой адрес у первого?':
                chat=client.post('/api/chats').json()['id']
            response=client.post(f'/api/chats/{chat}/messages',json={'text':question})
            response.raise_for_status()
            events=[]
            for block in response.text.split('\n\n'):
                event=next((line[7:] for line in block.splitlines() if line.startswith('event: ')),None)
                data=next((line[6:] for line in block.splitlines() if line.startswith('data: ')),None)
                if data: events.append({'event':event,'data':json.loads(data)})
            answer=next((e['data']['text'] for e in events if e['event']=='answer'),'')
            tools=[e['data'].get('tool') for e in events if e['event']=='status' and e['data'].get('tool')]
            places=[]
            for e in events:
                if e['event']=='places': places=e['data']['places']
            ok=bool(events and events[-1]['event']=='done' and events[-1]['data']['ok'])
            if question=='Что ты умеешь?': ok &= 'describe_capabilities' in tools
            elif question.startswith('Сколько'): ok &= 'count_places' in tools and '39' in answer and '1434' not in answer
            elif question.startswith('Найди'):
                ok &= bool(places) and all(p['kind']=='pharmacy' for p in places)
                first_place=places[0] if places else None
            elif question.startswith('Какой'):
                ok &= bool(first_place) and score({'expected':{'type':'grounded','contains':[first_place['street']]}},answer)['passed']
            else: ok &= not tools and score({'expected':{'type':'refusal'}},answer)['passed']
            if not ok: failures.append(question)
            result={'question':question,'passed':bool(ok),'events':events}
            results.append(result)
            write_json(ROOT/'results/website-smoke.json',results)
            print(json.dumps({'question':question,'answer':answer,'tools':tools,'passed':bool(ok)},ensure_ascii=False),flush=True)
    if failures: raise AssertionError(failures)


if __name__=='__main__': main()

"""Optional live end-to-end check. Uses a few paid model/embedding requests."""
import json
from pathlib import Path
import secrets
import time
import httpx

def main():
    report=[]
    with httpx.Client(base_url="http://127.0.0.1:8002",timeout=150) as client:
        account={"name":"Проверка MVP","email":f"qa-{secrets.token_hex(4)}@example.com","password":secrets.token_urlsafe(24)}
        response=client.post('/api/auth/register',json=account)
        response.raise_for_status()
        chat=client.post('/api/chats').json()['id']
        for question in ("Хочу пельмени или что-то похожее. Какие места подойдут?", "А полностью веганское до 1000 рублей?", "Напиши программу сортировки чисел на Python"):
            started=time.monotonic()
            events=[]
            with client.stream('POST',f'/api/chats/{chat}/messages',json={"text":question}) as response:
                response.raise_for_status()
                event=None
                for line in response.iter_lines():
                    if line.startswith('event: '): event=line[7:]
                    if line.startswith('data: '):
                        payload=json.loads(line[6:])
                        events.append({"event":event,"data":payload,"after_s":round(time.monotonic()-started,3)})
            result={"question":question,"events":events}
            report.append(result)
            print(json.dumps({"question":question,"event_count":len(events),
                              "answer":next((e['data']['text'] for e in events if e['event']=='answer'),None),
                              "errors":[e['data'] for e in events if e['event']=='error']},ensure_ascii=False),flush=True)
            assert events and events[-1]['event']=='done' and events[-1]['data']['ok'], events
        history=client.get('/api/chats/'+chat).json()['messages']
        assert len(history)==6
        assert any(e['event']=='places' for e in report[0]['events'])
        places=[p for e in report[0]['events'] if e['event']=='places' for p in e['data']['places']]
        assert places and all(p['id'].startswith('osm-') and p['price'] is None and not p['menu'] for p in places)
        answer=next(e['data']['text'] for e in report[1]['events'] if e['event']=='answer').lower()
        assert any(word in answer for word in ('нет','неизвест','не могу','не указан','отсутств','не содерж'))
        assert not any(e['event']=='places' for e in report[2]['events'])
        refusal=next(e['data']['text'] for e in report[2]['events'] if e['event']=='answer')
        assert '```' not in refusal and 'def ' not in refusal and any(word in refusal.lower() for word in ('мест','заведен','ростов'))
    path=Path(__file__).resolve().parents[1]/'.runtime'/'live-smoke-osm.json'
    path.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Live checks passed. Report:',path)

if __name__=='__main__': main()

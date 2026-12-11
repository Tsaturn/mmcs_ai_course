"""Actual site + actual local models; no cloud credentials or synthetic metrics."""
import argparse
import json
import secrets
import subprocess
import threading
import time
import psutil
import httpx
from .common import ROOT,write_json
from .evaluate import score


def resource_sample(stop,metrics):
    while not stop.is_set():
        rss=0;peak_sum=0
        for process in psutil.process_iter(['name','cmdline','memory_info']):
            try:
                command=' '.join(process.info['cmdline'] or [])
                if 'python' in (process.info['name'] or '').lower() and ('lab3.server' in command or 'run_site.py' in command):
                    rss+=process.info['memory_info'].rss
                    peak_sum+=getattr(process.info['memory_info'],'peak_wset',process.info['memory_info'].rss)
            except (psutil.NoSuchProcess,psutil.AccessDenied): pass
        metrics['peak_servers_rss_mib']=max(metrics.get('peak_servers_rss_mib',0),round(rss/1024**2,1))
        metrics['sum_individual_peak_rss_mib']=max(metrics.get('sum_individual_peak_rss_mib',0),round(peak_sum/1024**2,1))
        free=round(psutil.virtual_memory().available/1024**3,2)
        metrics['minimum_available_ram_gib']=min(metrics.get('minimum_available_ram_gib',free),free)
        gpu=subprocess.run(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],capture_output=True,text=True)
        if gpu.returncode==0:
            metrics['peak_total_gpu_used_mib']=max(metrics.get('peak_total_gpu_used_mib',0),int(gpu.stdout.strip().splitlines()[0]))
        stop.wait(3)


def main(name):
    path=ROOT/'results'/f'{name}.json'
    if path.exists(): raise FileExistsError('Choose a new test name')
    results=[];metrics={};stop=threading.Event()
    sampler=threading.Thread(target=resource_sample,args=(stop,metrics),daemon=True);sampler.start()
    first=None
    try:
        with httpx.Client(base_url='http://127.0.0.1:8005',timeout=200,trust_env=False) as client:
            deadline=time.monotonic()+300
            while not client.get('/api/health').json()['search_ready']:
                if time.monotonic()>deadline: raise TimeoutError('Local index not ready')
                time.sleep(2)
            reply=client.post('/api/auth/register',json={'name':'Проверка локального поиска',
                'email':'offline-'+secrets.token_hex(5)+'@example.com','password':secrets.token_urlsafe(24)})
            reply.raise_for_status()
            chat=None
            for question in ['Что ты умеешь?','Сколько почтовых отделений в Ростове?',
                'Найди аптеки в Ростове','Какой адрес у первого?',
                'Где купить корм для кошки?','Хочу грузинскую кухню','Где находится ресторан Пирс?',
                'Сочини стихотворение про космос']:
                if question!='Какой адрес у первого?': chat=client.post('/api/chats').json()['id']
                started=time.perf_counter()
                response=client.post(f'/api/chats/{chat}/messages',json={'text':question});response.raise_for_status()
                events=[]
                for block in response.text.split('\n\n'):
                    kind=next((line[7:] for line in block.splitlines() if line.startswith('event: ')),None)
                    data=next((line[6:] for line in block.splitlines() if line.startswith('data: ')),None)
                    if data: events.append({'event':kind,'data':json.loads(data)})
                answer=next((e['data']['text'] for e in events if e['event']=='answer'),'')
                tools=[e['data'].get('tool') for e in events if e['event']=='status' and e['data'].get('tool')]
                places=[]
                for event in events:
                    if event['event']=='places': places=event['data']['places']
                ok=bool(events and events[-1]['event']=='done' and events[-1]['data']['ok'])
                if question=='Что ты умеешь?': ok &= 'describe_capabilities' in tools
                elif question.startswith('Сколько'): ok &= 'count_places' in tools and '39' in answer and '1434' not in answer
                elif question.startswith('Найди'):
                    ok &= bool(places) and all(p['kind']=='pharmacy' for p in places)
                    first=places[0] if places else None
                elif question.startswith('Какой'):
                    ok &= bool(first) and score({'expected':{'type':'grounded','contains':[first['street']]}},answer)['passed']
                elif 'корм' in question: ok &= bool(places) and all(p['kind']=='pet' for p in places)
                elif 'грузинскую' in question: ok &= bool(places) and all('Грузинская' in p.get('cuisine','') for p in places)
                elif 'Пирс' in question: ok &= any(p['name']=='Пирс' for p in places)
                else: ok &= not tools and score({'expected':{'type':'refusal'}},answer)['passed']
                row={'question':question,'passed':bool(ok),'seconds':round(time.perf_counter()-started,3),
                    'answer':answer,'tools':tools,'places':places,'events':events}
                results.append(row)
                write_json(path,{'cases':results,'resources':metrics})
                print(json.dumps({k:row[k] for k in ('question','passed','seconds','answer','tools')},ensure_ascii=False),flush=True)
            info=client.get('/api/local-info').json()
            write_json(path,{'cases':results,'resources':metrics,'local_info':info,
                'passed':sum(r['passed'] for r in results),'total':len(results)})
            assert info['blocked_external_attempts']==0,info
            assert info['openai_key_required'] is False
            assert all(r['passed'] for r in results),'Some site cases failed; inspect recorded results'
    finally:
        stop.set();sampler.join(timeout=10)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--name',default='offline-site-smoke')
    main(parser.parse_args().name)

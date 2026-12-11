"""One-command launcher; owns only the two processes it starts."""
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.request
import json
import psutil

ROOT=Path(__file__).resolve().parent


def health(port,path):
    try:
        opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(f'http://127.0.0.1:{port}{path}',timeout=2) as response:
            return json.load(response)
    except (OSError,ValueError): return None


def main():
    from lab3.search_models import model_path
    for role in ('embedding','reranker'): model_path(role)
    if not (ROOT/'adapters/aligned-v2/adapter_model.safetensors').exists():
        raise RuntimeError('Adapter v2 is missing; clone the full repository')
    for port in (8004,8005):
        with socket.socket() as test:
            if test.connect_ex(('127.0.0.1',port))==0:
                raise RuntimeError(f'Port {port} is already in use; stop the previous local server')
    logs=ROOT/'.runtime'/'launcher';logs.mkdir(parents=True,exist_ok=True)
    env=os.environ.copy()
    for key in ('OPENAI_API_KEY','OPENAI_BASE_URL','GOOGLE_API_KEY','GEMINI_API_KEY',
                'HF_TOKEN','HUGGING_FACE_HUB_TOKEN'):
        env.pop(key,None)
    env.update(PYTHON_DOTENV_DISABLED='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
        OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',LITELLM_LOCAL_MODEL_COST_MAP='True',OTEL_SDK_DISABLED='true',
        NO_PROXY='127.0.0.1,localhost,::1',PYTHONIOENCODING='utf-8',PYTHONUTF8='0')
    children=[];streams=[];owned={}
    try:
        for name,args,port,path in [
            ('model',['-m','lab3.server','--adapter',str(ROOT/'adapters/aligned-v2')],8004,'/health'),
            ('site',[str(ROOT/'run_site.py')],8005,'/api/health')]:
            stream=(logs/f'{name}.log').open('w',encoding='utf-8');streams.append(stream)
            creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0
            # Keep our logs UTF-8 but let native Windows diagnostic commands
            # use the system code page (some CUDA libraries spawn them).
            child=subprocess.Popen([sys.executable,'-u',*args],cwd=ROOT,env=env,
                stdout=stream,stderr=subprocess.STDOUT,creationflags=creationflags)
            children.append(child)
            owned[child.pid]=psutil.Process(child.pid)
            print(f'Starting {name}; log: {logs / (name+".log")}',flush=True)
            deadline=time.monotonic()+300
            while not health(port,path):
                if child.poll() is not None: raise RuntimeError(f'{name} stopped; see its log')
                if time.monotonic()>deadline: raise TimeoutError(f'{name} did not start in 5 minutes')
                time.sleep(1)
            for descendant in psutil.Process(child.pid).children(recursive=True):
                owned[descendant.pid]=descendant
        print('Site: http://127.0.0.1:8005 — no OpenAI key required.',flush=True)
        print('The first run builds a local index. Stop both servers with Ctrl+C.',flush=True)
        while all(child.poll() is None for child in children): time.sleep(1)
        raise RuntimeError('One of the local servers stopped; see logs')
    except KeyboardInterrupt:
        print('\nStopping local servers...',flush=True)
    finally:
        # Windows venv's python.exe can spawn the actual interpreter as a
        # child. Terminate our complete trees, never unrelated Python apps.
        for child in children:
            try:
                for descendant in psutil.Process(child.pid).children(recursive=True):
                    owned[descendant.pid]=descendant
            except psutil.NoSuchProcess: pass
        for process in reversed(list(owned.values())):
            try: process.terminate()
            except psutil.NoSuchProcess: pass
        _,alive=psutil.wait_procs(list(owned.values()),timeout=20)
        for process in alive:
            try: process.kill()
            except psutil.NoSuchProcess: pass
        for child in children:
            try: child.wait(timeout=5)
            except subprocess.TimeoutExpired: pass
        for stream in streams: stream.close()


if __name__=='__main__':
    try: main()
    except Exception as error:
        print(f'Startup failed: {error}',file=sys.stderr)
        raise SystemExit(1)

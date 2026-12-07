"""Sequential GPU evaluations after the separately started v2 training completes."""
import json
import subprocess
import sys
import time
from .common import ROOT


def main():
    deadline=time.monotonic()+3600
    target=ROOT/'results/aligned-v2-training.json'
    print('Waiting for completed aligned-v2 training metadata',flush=True)
    while not target.exists():
        if time.monotonic()>deadline: raise TimeoutError('Training did not complete within one hour')
        time.sleep(5)
    json.loads(target.read_text(encoding='utf-8'))
    time.sleep(2)
    steps=[
        ['lab3.evaluate_v2','--name','base-test'],
        ['lab3.evaluate_v2','--name','v1-test','--adapter','adapters/aligned'],
        ['lab3.evaluate_v2','--name','v2-test','--adapter','adapters/aligned-v2'],
        ['lab3.evaluate_v2','--name','v2-dev','--split','dev','--adapter','adapters/aligned-v2'],
        ['lab3.evaluate','--name','v2-regression','--adapter','adapters/aligned-v2'],
        ['lab3.report_v2']]
    logs=ROOT/'.runtime'/'v2';logs.mkdir(parents=True,exist_ok=True)
    for index,step in enumerate(steps):
        name=step[step.index('--name')+1] if '--name' in step else 'report'
        path=logs/f'{name}.log'
        if path.exists(): raise FileExistsError(path)
        print(f'Starting {index+1}/{len(steps)}: {name}',flush=True)
        with path.open('w',encoding='utf-8') as stream:
            result=subprocess.run([sys.executable,'-X','utf8','-u','-m',*step],cwd=ROOT,
                stdout=stream,stderr=subprocess.STDOUT,timeout=2400)
        if result.returncode:
            print(path.read_text(encoding='utf-8')[-3000:],flush=True)
            raise RuntimeError(f'{name} failed: {result.returncode}')
        print(f'Completed: {name}',flush=True)
    print('All v2 evaluations and report completed',flush=True)


if __name__=='__main__': main()

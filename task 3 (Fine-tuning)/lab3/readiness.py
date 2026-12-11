"""Fast, offline validation of the bootstrap stamp, versions, and cached assets."""
import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
from .common import ROOT,MODEL,REVISION
from .search_models import MODELS

INPUTS=('setup.ps1','requirements-local-lock.txt','lab3/search_models.py','lab3/readiness.py')


def fingerprint(root):
    digest=hashlib.sha256()
    for name in INPUTS:
        digest.update(name.encode('utf-8'))
        digest.update((root/name).read_bytes())
    return digest.hexdigest()


def validate_assets(root):
    for repo,revision in [*MODELS.values(),(MODEL,REVISION)]:
        folder=root/'models'/('models--'+repo.replace('/','--'))/'snapshots'/revision
        for name in ('model.safetensors','config.json','tokenizer_config.json','tokenizer.json'):
            if not (folder/name).is_file() or not (folder/name).stat().st_size:
                raise ValueError(f'Missing model asset: {folder.name}/{name}')
    folder=root/'adapters/aligned-v2'
    for line in (folder/'SHA256SUMS').read_text(encoding='ascii').splitlines():
        digest,name=line.split('  ')
        if hashlib.sha256((folder/name).read_bytes()).hexdigest()!=digest:
            raise ValueError('Adapter checksum mismatch')
    for name in ('app/main.py','data/places.json'):
        if not (root.parent/'task 2'/name).is_file():
            raise ValueError('Clone the whole repository: sibling task 2 sources/data are required')


def validate_versions(root):
    for line in (root/'requirements-local-lock.txt').read_text(encoding='utf-8-sig').splitlines():
        if not line.strip() or line.startswith('#'): continue
        package,expected=line.split('==',1)
        if version(package)!=expected:
            raise ValueError(f'Dependency version differs: {package}')


def stamp(root=ROOT):
    validate_versions(root)
    validate_assets(root)
    path=root/'.runtime/setup-state.json'
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps({'fingerprint':fingerprint(root),
        'verified_at':datetime.now(timezone.utc).isoformat()},indent=2),encoding='utf-8')


def check(root=ROOT):
    state=json.loads((root/'.runtime/setup-state.json').read_text(encoding='utf-8'))
    if state['fingerprint']!=fingerprint(root): raise ValueError('Setup inputs changed')
    validate_versions(root)
    validate_assets(root)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--stamp',action='store_true')
    args=parser.parse_args()
    try:
        if args.stamp: stamp()
        else: check()
        print('Environment, pinned packages, models and adapter are ready.')
    except Exception as error:
        print(f'Setup required: {error}')
        raise SystemExit(1)

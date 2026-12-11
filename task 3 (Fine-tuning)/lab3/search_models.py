"""Pinned, public search models. Runtime always loads from local files."""
from pathlib import Path
from .common import ROOT

MODELS = {
    'embedding': ('intfloat/multilingual-e5-small', '614241f622f53c4eeff9890bdc4f31cfecc418b3'),
    'reranker': ('BAAI/bge-reranker-v2-m3', '953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e'),
}


def model_path(role):
    repo, revision = MODELS[role]
    path = ROOT/'models'/('models--'+repo.replace('/', '--'))/'snapshots'/revision
    if not (path/'model.safetensors').exists():
        raise FileNotFoundError(f'{role} model missing. Run setup.ps1 first.')
    return path


def download():
    from huggingface_hub import snapshot_download
    from .common import MODEL, REVISION
    patterns=['config.json','generation_config.json','model.safetensors','tokenizer*.json',
              'special_tokens_map.json','sentencepiece.bpe.model','merges.txt','vocab.json','vocab.txt','README.md','LICENSE*']
    for role, (repo, revision) in {**MODELS, 'agent': (MODEL, REVISION)}.items():
        print(f'Downloading {role}: {repo}@{revision}', flush=True)
        # Serial downloads avoid a HF symlink-capability detection race on
        # Windows without Developer Mode. No administrator rights are needed.
        snapshot_download(repo_id=repo, revision=revision, cache_dir=ROOT/'models',
                          allow_patterns=patterns, max_workers=1,token=False)
    print('All models cached. Runtime can work without internet or API keys.', flush=True)


if __name__ == '__main__': download()

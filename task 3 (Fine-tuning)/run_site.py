"""Reuse the committed MVP; override only its main LLM and runtime configuration.

Run this using task 2's environment, alongside lab3.server in task 3 (Fine-tuning)'s environment.
Qdrant, embeddings and relevance checking remain the existing search subsystem.
"""
import sys
from pathlib import Path
from dataclasses import replace

ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parent/'task 2'
sys.path.insert(0,str(PROJECT))
from app.config import Settings
from app.search import SearchService
from app.main import create_app
import app.main as web
from app.metrics import cost as remote_cost


def local_cost(usage,settings):
    remote=[u for u in usage if u['component']!='agent']
    # Local model tokens have no provider fee; external search calls still do.
    return remote_cost(remote,settings) if remote else 0.0


def application():
    remote=Settings.from_env()
    local=replace(remote,runtime=ROOT/'.runtime'/'web',base_url='http://127.0.0.1:8004/v1',
                  api_key='local',model='qwen3-local',concurrency=1,turn_timeout=180)
    web.cost=local_cost
    return create_app(local,search_factory=lambda _:SearchService(remote))


if __name__=='__main__':
    import uvicorn
    uvicorn.run(application(),host='127.0.0.1',port=8005)

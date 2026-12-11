"""Fully local site: Qwen on CUDA, CPU search models, isolated Qdrant index."""
import os
import sys
from pathlib import Path

# Do not read the previous assignment's cloud credentials, even when present.
os.environ['PYTHON_DOTENV_DISABLED']='1'
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
os.environ['LITELLM_LOCAL_MODEL_COST_MAP']='True'
os.environ['OTEL_SDK_DISABLED']='true'
os.environ['NO_PROXY']='127.0.0.1,localhost,::1'
from lab3.offline_guard import block_external_network, blocked_hosts
block_external_network()

ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parent/'task 2'
sys.path.insert(0,str(PROJECT))
from app.config import Settings
from app.main import create_app
import app.main as web
from lab3.local_search import LocalSearchService
from lab3.local_adk import LocalADKModel
from app.agent import AgentService


def local_cost(usage,settings):
    # No provider fee; electricity/hardware costs are outside this metric.
    return 0.0


def application():
    local=Settings(runtime=ROOT/'.runtime'/'web',base_url='http://127.0.0.1:8004/v1',
        api_key='local',model='qwen3-local',concurrency=1,turn_timeout=180,
        embedding_model='local-multilingual-e5-small',
        admin_emails=tuple(e.strip().lower() for e in os.getenv('ADMIN_EMAILS','admin@example.com').split(',') if e.strip()))
    web.cost=local_cost
    app=create_app(local,search_factory=LocalSearchService,
        agent_factory=lambda settings,search:AgentService(settings,search,model=LocalADKModel()))
    @app.get('/api/local-info')
    async def local_info():
        search=app.state.search
        return {'mode':'local','openai_key_required':False,'search_device':'cpu',
            'search_ready':search.ready,'indexed_places':len(search.places),
            'blocked_external_attempts':len(blocked_hosts),
            'model_load_metrics':getattr(search.models,'load_metrics',{}),
            'ranker_metrics':search.models.last_metrics}
    return app


if __name__=='__main__':
    import uvicorn
    uvicorn.run(application(),host='127.0.0.1',port=8005)

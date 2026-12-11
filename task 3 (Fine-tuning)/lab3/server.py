"""Single-request, localhost OpenAI-compatible transport for the real local model.

The parser only translates generated tool_call markup. It never chooses a tool.
"""
import argparse
import asyncio
from contextlib import asynccontextmanager
import json
import time
import uuid
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from .common import TOOLS, parse_output


def compact_result(value):
    if isinstance(value,list): return [compact_result(x) for x in value[:6]]
    if isinstance(value,dict):
        omitted={'source_url','description','cuisine_raw','features','brand','score','osm_type','category','menu','rating','price'}
        return {k:compact_result(v) for k,v in value.items() if k not in omitted}
    return value


def prepare(messages,tools):
    result=[]
    for original in messages:
        m=dict(original)
        if isinstance(m.get('content'),list):
            m['content']='\n'.join(p.get('text','') for p in m['content'] if p.get('type')=='text')
        if m.get('role')=='tool':
            try: m['content']=json.dumps(compact_result(json.loads(m['content'])),ensure_ascii=False)
            except (ValueError,TypeError): pass
        result.append(m)
    # Same concise schemas in train/eval/site; preserve unknown schemas as supplied.
    known={t['function']['name']:t for t in TOOLS}
    return result,[known.get(t.get('function',{}).get('name'),t) for t in tools or []]


def create_app(adapter=None,model_factory=None):
    lock=asyncio.Semaphore(1)
    @asynccontextmanager
    async def lifespan(app):
        factory=model_factory
        if factory is None:
            from .runtime import LocalModel
            factory=LocalModel
        app.state.local=await asyncio.to_thread(factory,adapter)
        yield
    app=FastAPI(title='Lab 3 local Qwen',lifespan=lifespan)
    @app.get('/health')
    async def health(): return {'status':'ok','adapter':str(adapter),'concurrency':1}
    @app.get('/v1/models')
    async def models(): return {'object':'list','data':[{'id':'qwen3-local','object':'model','owned_by':'local'}]}
    @app.post('/v1/chat/completions')
    async def completion(body:dict):
        if not isinstance(body.get('messages'),list): raise HTTPException(422,'messages required')
        messages,tools=prepare(body['messages'],body.get('tools'))
        async with lock:
            try:
                generation=asyncio.create_task(asyncio.to_thread(app.state.local.generate,messages,tools,
                    min(int(body.get('max_completion_tokens',body.get('max_tokens',256))),384)))
                try:
                    output=await asyncio.shield(generation)
                except asyncio.CancelledError:
                    # A cancelled coroutine cannot stop the CUDA worker thread.
                    # Retain the one-generation lock until that worker finishes.
                    await generation
                    raise
                content,calls=parse_output(output['text'])
            except ValueError as exc: raise HTTPException(422,str(exc))
        identifier='chatcmpl-'+uuid.uuid4().hex
        base={'id':identifier,'created':int(time.time()),'model':body.get('model','qwen3-local')}
        usage={'prompt_tokens':output['input_tokens'],'completion_tokens':output['output_tokens'],
               'total_tokens':output['input_tokens']+output['output_tokens']}
        reason='tool_calls' if calls else 'stop'
        if not body.get('stream'):
            message={'role':'assistant','content':content or None}
            if calls: message['tool_calls']=calls
            return {**base,'object':'chat.completion','choices':[{'index':0,'message':message,'finish_reason':reason}],'usage':usage}
        async def events():
            # A completion is buffered to parse tool calls safely, then sent as
            # protocol chunks. Do not claim true token-by-token generation.
            delta={'role':'assistant'}
            if content: delta['content']=content
            if calls: delta['tool_calls']=[{'index':i,**c} for i,c in enumerate(calls)]
            for payload in [
                {**base,'object':'chat.completion.chunk','choices':[{'index':0,'delta':delta,'finish_reason':None}]},
                {**base,'object':'chat.completion.chunk','choices':[{'index':0,'delta':{},'finish_reason':reason}]},
                {**base,'object':'chat.completion.chunk','choices':[],'usage':usage},
            ]: yield 'data: '+json.dumps(payload,ensure_ascii=False)+'\n\n'
            yield 'data: [DONE]\n\n'
        return StreamingResponse(events(),media_type='text/event-stream')
    return app


if __name__=='__main__':
    from .offline_guard import block_external_network
    block_external_network()
    parser=argparse.ArgumentParser()
    parser.add_argument('--adapter')
    parser.add_argument('--port',type=int,default=8004)
    args=parser.parse_args()
    import uvicorn
    uvicorn.run(create_app(args.adapter),host='127.0.0.1',port=args.port)

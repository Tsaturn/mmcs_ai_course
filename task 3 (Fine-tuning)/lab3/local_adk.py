"""ADK transport for our localhost model, without cloud SDK metadata requests.

Qwen selects actions and arguments. After a successful tool call, presentation
is rendered from that tool's actual fields, with no second speculative answer.
Raw fine-tuning evaluations do not use this presentation layer.
"""
import json
import httpx
from google.adk.models.base_llm import BaseLlm
from google.adk.models._capabilities import LlmCapabilities
from google.adk.models.llm_response import LlmResponse
from google.genai import types
from .common import TOOLS


def text_parts(content):
    if isinstance(content,str): return content
    return '\n'.join(p.text for p in getattr(content,'parts',[]) or [] if p.text and not p.thought)


def chat_messages(request):
    messages=[]
    system=text_parts(request.config.system_instruction)
    if system: messages.append({'role':'system','content':system})
    known_calls={}
    for content in request.contents:
        parts=content.parts or []
        responses=[p.function_response for p in parts if p.function_response]
        if responses:
            for response in responses:
                messages.append({'role':'tool','tool_call_id':response.id or known_calls.get(response.name,''),
                    'content':json.dumps(response.response,ensure_ascii=False)})
            continue
        message={'role':'assistant' if content.role=='model' else 'user','content':text_parts(content)}
        calls=[]
        for part in parts:
            if not part.function_call: continue
            call=part.function_call
            identifier=call.id or f'call_{len(calls)+1}'
            known_calls[call.name]=identifier
            calls.append({'id':identifier,'type':'function','function':{'name':call.name,
                'arguments':json.dumps(call.args or {},ensure_ascii=False)}})
        if calls: message['tool_calls']=calls
        messages.append(message)
    return messages


def render_results(responses):
    sections=[]
    for response in responses:
        data=response.response or {}
        if data.get('error'):
            sections.append('Не удалось получить сведения. Уточните, какое место вас интересует.')
        elif response.name=='describe_capabilities':
            sections.append('Я могу:\n'+'\n'.join('• '+s for s in data.get('capabilities',[])))
            if data.get('limitations'): sections.append('Ограничения:\n'+'\n'.join('• '+s for s in data['limitations']))
            if data.get('examples'): sections.append('Например: '+data['examples'][0])
        elif 'places' in data:
            places=data['places']
            if not places: sections.append('Подходящие места не найдены.')
            else:
                lines=[]
                for place in places[:6]:
                    line=f"{place['name']} — {place['street']}."
                    if response.name=='get_place_details':
                        line+=' '+(place.get('hours') or 'Часы работы не указаны')+'.'
                        if place.get('phone'): line+=' Телефон: '+place['phone']+'.'
                    if place.get('distance_m') is not None: line+=f" {place['distance_m']} м по прямой."
                    lines.append(line)
                sections.append('\n'.join(lines))
        elif 'count' in data:
            sections.append(f"В доступном каталоге — {data['count']}. Это количество доступных записей по запросу.")
    return '\n\n'.join(sections) or 'Данные получены. Уточните, какие сведения вас интересуют.'


class LocalADKModel(BaseLlm):
    model: str='qwen3-local'

    @property
    def capabilities(self): return LlmCapabilities(output_schema_and_tools=False)

    async def generate_content_async(self,llm_request,stream=False):
        last=llm_request.contents[-1] if llm_request.contents else None
        responses=[p.function_response for p in (last.parts or []) if p.function_response] if last else []
        if responses:
            # All five tools already return the facts needed for presentation.
            # This text is also persisted by ADK as the next assistant message.
            yield LlmResponse(content=types.Content(role='model',parts=[types.Part(text=render_results(responses))]),
                partial=False,turn_complete=True,custom_metadata={'presentation':'structured_tool_result'})
            return
        async with httpx.AsyncClient(timeout=180,trust_env=False) as client:
            reply=await client.post('http://127.0.0.1:8004/v1/chat/completions',json={
                'model':self.model,'messages':chat_messages(llm_request),'tools':TOOLS,
                'max_tokens':256,'stream':False})
            reply.raise_for_status()
            data=reply.json()
        message=data['choices'][0]['message'];parts=[]
        if message.get('content'): parts.append(types.Part(text=message['content']))
        for call in message.get('tool_calls',[]):
            function=call['function']
            parts.append(types.Part(function_call=types.FunctionCall(id=call['id'],name=function['name'],
                args=json.loads(function['arguments']))))
        usage=data.get('usage',{})
        yield LlmResponse(content=types.Content(role='model',parts=parts),partial=False,turn_complete=True,
            usage_metadata=types.GenerateContentResponseUsageMetadata(prompt_token_count=usage.get('prompt_tokens',0),
                candidates_token_count=usage.get('completion_tokens',0),total_token_count=usage.get('total_tokens',0)))

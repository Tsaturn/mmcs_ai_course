import asyncio
import json
from google.adk.models.llm_request import LlmRequest
from google.genai import types
from lab3.local_adk import LocalADKModel,chat_messages,render_results


def test_context_conversion_preserves_tool_ids_and_observations():
    request=LlmRequest(contents=[
        types.Content(role='user',parts=[types.Part(text='Найди аптеку')]),
        types.Content(role='model',parts=[types.Part(function_call=types.FunctionCall(
            id='call_x',name='semantic_search',args={'query':'аптека'}))]),
        types.Content(role='user',parts=[types.Part(function_response=types.FunctionResponse(
            id='call_x',name='semantic_search',response={'places':[]}))])])
    messages=chat_messages(request)
    assert messages[1]['tool_calls'][0]['id']=='call_x'
    assert messages[2]['tool_call_id']=='call_x'
    assert json.loads(messages[2]['content'])=={'places':[]}


def test_tool_presentation_makes_no_http_call_and_uses_only_actual_fields(monkeypatch):
    import httpx
    def forbidden(*args,**kwargs): raise AssertionError('No extra generation after tool facts')
    monkeypatch.setattr(httpx,'AsyncClient',forbidden)
    request=LlmRequest(contents=[types.Content(role='user',parts=[types.Part(
        function_response=types.FunctionResponse(name='semantic_search',response={
            'places':[{'id':'p1','name':'Аптека','street':'Пушкинская 1'}]}))])])
    async def check():
        responses=[r async for r in LocalADKModel().generate_content_async(request)]
        assert len(responses)==1
        assert responses[0].content.parts[0].text=='Аптека — Пушкинская 1.'
        assert responses[0].custom_metadata['presentation']=='structured_tool_result'
    asyncio.run(check())

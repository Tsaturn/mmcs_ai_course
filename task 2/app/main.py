import asyncio
from collections import defaultdict, deque
from contextlib import asynccontextmanager, suppress
import json
import logging
import time
from urllib.parse import urlparse
import uuid
from typing import Literal

import aiosqlite
from fastapi import FastAPI, Depends, HTTPException, Request, Response, Query
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, EmailStr, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware
from .config import ROOT, Settings
from .store import Store
from .search import SearchService
from .agent import AgentService
from .metrics import observe, cost

log = logging.getLogger("mesto")

class Credentials(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8,max_length=128)

class Registration(Credentials):
    name: str = Field(min_length=1,max_length=50)

class Question(BaseModel):
    text: str = Field(min_length=1,max_length=3000)

class Feedback(BaseModel):
    rating: Literal[-1, 1]
    reason: Literal['', 'not_relevant', 'wrong_address', 'not_found', 'other'] = ''

def create_app(settings=None, *, search_factory=SearchService, agent_factory=AgentService):
    settings = settings or Settings.from_env()
    busy = set()
    rate = defaultdict(deque)
    semaphore = asyncio.Semaphore(settings.concurrency)

    @asynccontextmanager
    async def lifespan(app):
        settings.runtime.mkdir(parents=True,exist_ok=True)
        store = Store(settings.runtime / "app.db")
        await store.initialize()
        search = search_factory(settings)
        agent = agent_factory(settings,search)
        app.state.store,app.state.search,app.state.agent = store,search,agent
        async def warmup():
            if settings.api_key:
                try:
                    await search.initialize()
                except Exception:
                    log.error("Search initialization failed; retry will occur on the next search")
        warm = asyncio.create_task(warmup())
        try:
            yield
        finally:
            warm.cancel()
            with suppress(asyncio.CancelledError):
                await warm
            await agent.close()
            await search.close()

    app = FastAPI(title="Место · Task 2",lifespan=lifespan,docs_url="/api/docs")
    app.add_middleware(TrustedHostMiddleware,allowed_hosts=["localhost","127.0.0.1","testserver"])

    @app.middleware("http")
    async def browser_security(request, call_next):
        origin = request.headers.get("origin")
        if request.method not in ("GET","HEAD","OPTIONS") and origin:
            if urlparse(origin).netloc != request.headers.get("host"):
                return JSONResponse({"detail":"Запрос с другого сайта отклонён."},status_code=403)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "same-origin"
        response.headers["Content-Security-Policy"] = "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'self'; form-action 'self'"
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.exception_handler(RequestValidationError)
    async def validation_error(request, exc):
        return JSONResponse({"detail":"Проверьте поля: корректный email, пароль от 8 символов, сообщение до 3000 символов."},status_code=422)

    def limit(request, bucket, maximum, seconds=300):
        now = time.monotonic()
        key = (request.client.host if request.client else "local",bucket)
        entries = rate[key]
        while entries and entries[0] < now-seconds:
            entries.popleft()
        if len(entries) >= maximum:
            raise HTTPException(429,"Слишком много попыток. Попробуйте через несколько минут.")
        entries.append(now)
        if len(rate)>5000:
            for old in list(rate):
                if not rate[old] or rate[old][-1] < now-seconds:
                    del rate[old]

    async def user(request: Request):
        account = await app.state.store.user_for_token(request.cookies.get("mesto_session"))
        if not account:
            raise HTTPException(401,"Войдите в аккаунт, чтобы продолжить.")
        return account

    async def owned(account, chat_id):
        chat = await app.state.store.chat(account["id"],chat_id)
        if not chat:
            raise HTTPException(404,"Диалог не найден.")
        return chat

    async def sign_in(response, account):
        token = await app.state.store.issue_session(account["id"])
        response.set_cookie("mesto_session",token,httponly=True,secure=settings.cookie_secure,
                            samesite="strict",max_age=604800,path="/")
        return {**account,'is_admin':account['email'].lower() in settings.admin_emails}

    @app.get("/api/health")
    async def health():
        return {"status":"ok","catalog_count":len(app.state.search.places),
                "search_ready":app.state.search.ready,"configured":bool(settings.api_key),
                "catalog_type":"OpenStreetMap / ODbL"}

    @app.get("/api/catalog")
    async def catalog():
        return {"places":app.state.search.places,"demonstration":False,"source":"© OpenStreetMap contributors","license":"ODbL","source_url":"https://www.openstreetmap.org/copyright"}

    @app.post("/api/auth/register",status_code=201)
    async def register(data: Registration, request: Request, response: Response):
        limit(request,"auth",10)
        name = data.name.strip()
        if not name:
            raise HTTPException(422,"Укажите имя.")
        try:
            account = await app.state.store.register(str(data.email),name,data.password)
        except aiosqlite.IntegrityError:
            raise HTTPException(409,"Этот email уже зарегистрирован. Попробуйте войти.")
        return await sign_in(response,account)

    @app.post("/api/auth/login")
    async def login(data: Credentials, request: Request, response: Response):
        limit(request,"auth",10)
        account = await app.state.store.login(str(data.email),data.password)
        if not account:
            raise HTTPException(401,"Неверный email или пароль.")
        return await sign_in(response,account)

    @app.post("/api/auth/logout",status_code=204)
    async def logout(request: Request, response: Response):
        token = request.cookies.get("mesto_session")
        if token:
            await app.state.store.revoke(token)
        response.delete_cookie("mesto_session",path="/",samesite="strict")

    @app.get("/api/auth/me")
    async def me(account=Depends(user)):
        return {**account,'is_admin':account['email'].lower() in settings.admin_emails}

    @app.put('/api/messages/{message_id}/feedback')
    async def feedback(message_id: str, data: Feedback, account=Depends(user)):
        if data.rating == 1 and data.reason:
            raise HTTPException(422, 'Причина доступна для отрицательной оценки.')
        if not await app.state.store.set_feedback(account['id'],message_id,data.rating,data.reason):
            raise HTTPException(404, 'Ответ не найден или недоступен для оценки.')
        return data.model_dump()

    @app.get('/api/admin/stats')
    async def statistics(days: int = Query(30,ge=1,le=90), account=Depends(user)):
        if account['email'].lower() not in settings.admin_emails:
            raise HTTPException(403, 'Статистика доступна только владельцу.')
        return await app.state.store.statistics(days)

    @app.get("/api/chats")
    async def chats(account=Depends(user)):
        return {"chats":await app.state.store.chats(account["id"])}

    @app.post("/api/chats",status_code=201)
    async def new_chat(account=Depends(user)):
        if len(await app.state.store.chats(account["id"])) >= 100:
            raise HTTPException(409,"Достигнут лимит в 100 диалогов. Удалите ненужные.")
        return await app.state.store.create_chat(account["id"])

    @app.get("/api/chats/{chat_id}")
    async def get_chat(chat_id: str, account=Depends(user)):
        chat = await owned(account,chat_id)
        return {**chat,"messages":await app.state.store.messages(chat_id)}

    @app.delete("/api/chats/{chat_id}",status_code=204)
    async def delete_chat(chat_id: str, account=Depends(user)):
        await owned(account,chat_id)
        if chat_id in busy:
            raise HTTPException(409,"Сначала остановите ответ в этом диалоге.")
        busy.add(chat_id)
        try:
            await app.state.agent.delete(account["id"],chat_id)
            await app.state.store.delete_chat(account["id"],chat_id)
        finally:
            busy.discard(chat_id)

    @app.post("/api/chats/{chat_id}/messages")
    async def message(chat_id: str, data: Question, request: Request, account=Depends(user)):
        await owned(account,chat_id)
        limit(request,"messages",20,60)
        question = data.text.strip()
        if not question:
            raise HTTPException(422,"Введите вопрос.")
        if len(await app.state.store.messages(chat_id)) >= 100:
            raise HTTPException(409,"Диалог стал длинным. Создайте новый поиск.")
        if not settings.api_key:
            raise HTTPException(503,"Поиск временно недоступен. Попробуйте позже.")
        # Check and reserve without an await: concurrent requests cannot both enter.
        if chat_id in busy:
            raise HTTPException(409,"В этом диалоге уже формируется ответ.")
        busy.add(chat_id)
        queue = asyncio.Queue(maxsize=64)
        turn_id = uuid.uuid4().hex

        async def produce():
            answer = ""
            cards = {}
            status = "interrupted"
            message_id = None
            search_called = False
            started = time.time()
            clock = time.monotonic()
            scope = observe(turn_id)
            metrics = scope.__enter__()
            try:
                await app.state.store.append(chat_id,"user",question)
                await queue.put({"event":"meta","data":{"turn_id":turn_id,"chat_id":chat_id}})
                await queue.put({"event":"status","data":{"text":"Запрос принят. Подключаю помощника","stage":"queued"}})
                async with asyncio.timeout(settings.turn_timeout):
                    async with semaphore:
                        async for item in app.state.agent.stream(account["id"],chat_id,question):
                            if item['event']=='status' and item['data'].get('tool')=='semantic_search':
                                search_called = True
                            if item["event"] == "places":
                                if item['data'].get('replace'):
                                    cards.clear()
                                for place in item["data"]["places"]:
                                    cards[place["id"]] = place
                            if item["event"] == "answer":
                                answer = item["data"]["text"]
                            await queue.put(item)
                status = "complete"
                message_id = await app.state.store.append(chat_id,"assistant",answer,cards=list(cards.values())[:6])
            except asyncio.CancelledError:
                raise
            except Exception:
                status = "error"
                log.exception("Agent turn failed; turn_id=%s",turn_id)
                text = "Не удалось завершить поиск. Попробуйте ещё раз или начните новый диалог."
                message_id = await app.state.store.append(chat_id,"assistant",text,status="error")
                await queue.put({"event":"error","data":{"text":text,"turn_id":turn_id}})
            finally:
                try:
                    duration_ms = (time.monotonic()-clock)*1000
                    if status == "interrupted":
                        message_id = await app.state.store.append(chat_id,"assistant","Ответ остановлен. Можно продолжить диалог.",status="interrupted")
                    try:
                        await app.state.store.record_turn({'id':turn_id,'message_id':message_id,
                            'user_id':account['id'],'started':started,'duration_ms':duration_ms,'status':status,
                            'empty_result':int(not cards) if search_called else None,
                            'usage':metrics['usage'],
                            'cost_rub':cost(metrics['usage'],settings) if status=='complete' else None})
                    except Exception:
                        log.exception('Could not save turn metrics; turn_id=%s',turn_id)
                    if status != 'interrupted':
                        await queue.put({'event':'done','data':{'ok':status=='complete',
                            'turn_id':turn_id,'message_id':message_id}})
                finally:
                    scope.__exit__(None,None,None)
                    busy.discard(chat_id)

        async def events():
            producer = asyncio.create_task(produce())
            try:
                while True:
                    try:
                        item = await asyncio.wait_for(queue.get(),timeout=10)
                    except asyncio.TimeoutError:
                        if producer.done():
                            break
                        yield ": heartbeat\n\n"
                        continue
                    yield "event: " + item["event"] + "\ndata: " + json.dumps(item["data"],ensure_ascii=False) + "\n\n"
                    if item["event"] == "done":
                        break
            finally:
                producer.cancel()
                with suppress(asyncio.CancelledError):
                    await producer
                busy.discard(chat_id)
        return StreamingResponse(events(),media_type="text/event-stream",headers={"Cache-Control":"no-cache","X-Accel-Buffering":"no"})

    app.mount("/static",StaticFiles(directory=ROOT / "static"),name="static")
    @app.get("/")
    async def index():
        return FileResponse(ROOT / "static" / "index.html")
    return app

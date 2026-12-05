"""Persistent accounts, revocable sessions and user-owned conversations."""
import asyncio
from contextlib import asynccontextmanager
import hashlib
import hmac
import json
import secrets
import time
import uuid
import math
from datetime import datetime, timezone, timedelta
import aiosqlite

def password_hash(password: str, salt: str | None = None):
    salt = salt or secrets.token_hex(16)
    digest = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt), n=16384, r=8, p=1).hex()
    return f"scrypt${salt}${digest}"

def password_matches(password: str, stored: str):
    try:
        _, salt, _ = stored.split("$")
        return hmac.compare_digest(password_hash(password, salt), stored)
    except (ValueError, TypeError):
        return False

class Store:
    def __init__(self, path):
        self.path = path

    @asynccontextmanager
    async def connect(self):
        async with aiosqlite.connect(self.path, timeout=15) as db:
            db.row_factory = aiosqlite.Row
            await db.execute("PRAGMA foreign_keys=ON")
            yield db

    async def initialize(self):
        async with self.connect() as db:
            await db.executescript("""
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS users(id TEXT PRIMARY KEY, email TEXT UNIQUE NOT NULL, name TEXT NOT NULL, password TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS auth_sessions(token_hash TEXT PRIMARY KEY, user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE, expires REAL NOT NULL);
            CREATE TABLE IF NOT EXISTS chats(id TEXT PRIMARY KEY, user_id TEXT NOT NULL REFERENCES users(id), title TEXT NOT NULL, created REAL NOT NULL, updated REAL NOT NULL);
            CREATE INDEX IF NOT EXISTS chats_owner ON chats(user_id,updated);
            CREATE TABLE IF NOT EXISTS messages(id TEXT PRIMARY KEY, chat_id TEXT NOT NULL REFERENCES chats(id) ON DELETE CASCADE, role TEXT NOT NULL, content TEXT NOT NULL, status TEXT NOT NULL, cards TEXT NOT NULL, created REAL NOT NULL);
            CREATE INDEX IF NOT EXISTS messages_chat ON messages(chat_id,created);
            CREATE TABLE IF NOT EXISTS turns(id TEXT PRIMARY KEY, message_id TEXT, user_id TEXT NOT NULL,
              started REAL NOT NULL, duration_ms REAL NOT NULL, status TEXT NOT NULL, empty_result INTEGER,
              usage TEXT NOT NULL, cost_rub REAL);
            CREATE INDEX IF NOT EXISTS turns_started ON turns(started);
            CREATE TABLE IF NOT EXISTS feedback(message_id TEXT PRIMARY KEY REFERENCES messages(id) ON DELETE CASCADE,
              user_id TEXT NOT NULL REFERENCES users(id), rating INTEGER NOT NULL CHECK(rating IN (-1,1)),
              reason TEXT NOT NULL, updated REAL NOT NULL);
            """)
            await db.commit()

    async def register(self, email, name, password):
        user = {"id": uuid.uuid4().hex, "email": email.lower(), "name": name}
        hashed = await asyncio.to_thread(password_hash, password)
        async with self.connect() as db:
            await db.execute("INSERT INTO users VALUES(?,?,?,?)", (user["id"],user["email"],name,hashed))
            await db.commit()
        return user

    async def login(self, email, password):
        async with self.connect() as db:
            row = await (await db.execute("SELECT * FROM users WHERE email=?", (email.lower(),))).fetchone()
        # A dummy hash makes unknown users follow the same expensive code path.
        stored = row["password"] if row else "scrypt$" + "00"*16 + "$" + "00"*64
        valid = await asyncio.to_thread(password_matches, password, stored)
        return {k: row[k] for k in ("id","email","name")} if row and valid else None

    async def issue_session(self, user_id):
        token = secrets.token_urlsafe(32)
        async with self.connect() as db:
            await db.execute("DELETE FROM auth_sessions WHERE expires<?", (time.time(),))
            await db.execute("INSERT INTO auth_sessions VALUES(?,?,?)", (hashlib.sha256(token.encode()).hexdigest(),user_id,time.time()+604800))
            await db.commit()
        return token

    async def user_for_token(self, token):
        if not token:
            return None
        async with self.connect() as db:
            row = await (await db.execute("SELECT u.id,u.email,u.name FROM users u JOIN auth_sessions s ON u.id=s.user_id WHERE s.token_hash=? AND s.expires>?", (hashlib.sha256(token.encode()).hexdigest(), time.time()))).fetchone()
        return dict(row) if row else None

    async def revoke(self, token):
        async with self.connect() as db:
            await db.execute("DELETE FROM auth_sessions WHERE token_hash=?", (hashlib.sha256(token.encode()).hexdigest(),))
            await db.commit()

    async def create_chat(self, user_id):
        now = time.time()
        chat = {"id":uuid.uuid4().hex, "title":"Новый поиск", "created":now, "updated":now}
        async with self.connect() as db:
            await db.execute("INSERT INTO chats VALUES(?,?,?,?,?)", (chat["id"],user_id,chat["title"],now,now))
            await db.commit()
        return chat

    async def chat(self, user_id, chat_id):
        async with self.connect() as db:
            row = await (await db.execute("SELECT id,title,created,updated FROM chats WHERE user_id=? AND id=?", (user_id,chat_id))).fetchone()
        return dict(row) if row else None

    async def chats(self, user_id):
        async with self.connect() as db:
            rows = await (await db.execute("SELECT id,title,created,updated FROM chats WHERE user_id=? ORDER BY updated DESC LIMIT 100", (user_id,))).fetchall()
        return [dict(row) for row in rows]

    async def messages(self, chat_id):
        async with self.connect() as db:
            rows = await (await db.execute("SELECT m.*,f.rating,f.reason FROM messages m LEFT JOIN feedback f ON f.message_id=m.id WHERE m.chat_id=? ORDER BY m.created,m.id", (chat_id,))).fetchall()
        return [{**{k:v for k,v in dict(row).items() if k not in ('rating','reason')},
                 'feedback': {'rating':row['rating'],'reason':row['reason']} if row['rating'] else None,
                 "cards":json.loads(row["cards"])} for row in rows]

    async def append(self, chat_id, role, content, status="complete", cards=None):
        now = time.time()
        message_id = uuid.uuid4().hex
        async with self.connect() as db:
            await db.execute("INSERT INTO messages VALUES(?,?,?,?,?,?,?)", (message_id,chat_id,role,content,status,json.dumps(cards or [],ensure_ascii=False),now))
            await db.execute("UPDATE chats SET updated=?,title=CASE WHEN title='Новый поиск' AND ?='user' THEN ? ELSE title END WHERE id=?", (now,role,content[:38],chat_id))
            await db.commit()
        return message_id

    async def set_feedback(self, user_id, message_id, rating, reason):
        async with self.connect() as db:
            row = await (await db.execute("SELECT m.id FROM messages m JOIN chats c ON c.id=m.chat_id WHERE m.id=? AND c.user_id=? AND m.role='assistant' AND m.status='complete'", (message_id,user_id))).fetchone()
            if not row:
                return False
            await db.execute("INSERT INTO feedback VALUES(?,?,?,?,?) ON CONFLICT(message_id) DO UPDATE SET rating=excluded.rating,reason=excluded.reason,updated=excluded.updated", (message_id,user_id,rating,reason,time.time()))
            await db.commit()
        return True

    async def record_turn(self, turn):
        async with self.connect() as db:
            # Explicit columns also support older local databases with extra fields.
            await db.execute("INSERT INTO turns(id,message_id,user_id,started,duration_ms,status,empty_result,usage,cost_rub) VALUES(?,?,?,?,?,?,?,?,?)", (
                turn['id'],turn['message_id'],turn['user_id'],turn['started'],turn['duration_ms'],
                turn['status'],turn['empty_result'],json.dumps(turn['usage']),turn['cost_rub']))
            await db.commit()

    async def statistics(self, days):
        since = time.time() - days * 86400
        async with self.connect() as db:
            rows = [dict(r) for r in await (await db.execute("SELECT * FROM turns WHERE started>=? ORDER BY started", (since,))).fetchall()]
            feedback = [dict(r) for r in await (await db.execute("SELECT f.rating,f.reason,f.updated,t.id AS turn_id FROM feedback f JOIN messages m ON m.id=f.message_id LEFT JOIN turns t ON t.message_id=f.message_id WHERE COALESCE(t.started,m.created)>=? ORDER BY f.updated DESC", (since,))).fetchall()]
        completed = [r for r in rows if r['status']=='complete']
        durations = sorted(r['duration_ms'] for r in completed)
        searches = [r for r in completed if r['empty_result'] is not None]
        known_costs = [r['cost_rub'] for r in rows if r['cost_rub'] is not None]
        daily = {}
        for r in rows:
            day = datetime.fromtimestamp(r['started'], timezone(timedelta(hours=3))).date().isoformat()
            bucket = daily.setdefault(day, {'date':day,'questions':0,'errors':0})
            bucket['questions'] += 1
            bucket['errors'] += r['status']=='error'
        usage = {}
        for r in rows:
            for item in json.loads(r['usage']):
                bucket = usage.setdefault(item['component'], {'input_tokens':0,'output_tokens':0})
                bucket['input_tokens'] += item['input']
                bucket['output_tokens'] += item['output']
        return {'days':days,'questions':len(rows),'completed':len(completed),
                'errors':sum(r['status']=='error' for r in rows),
                'interrupted':sum(r['status']=='interrupted' for r in rows),
                'error_rate':sum(r['status']=='error' for r in rows)/len(rows) if rows else None,
                'searches':len(searches),'empty_results':sum(r['empty_result'] for r in searches),
                'empty_rate':sum(r['empty_result'] for r in searches)/len(searches) if searches else None,
                'median_ms':(durations[(len(durations)-1)//2]+durations[len(durations)//2])/2 if durations else None,
                'p95_ms':durations[math.ceil(len(durations)*.95)-1] if durations else None,
                'cost_rub':sum(known_costs) if known_costs else None,'costed_turns':len(known_costs),
                'usage':usage,'positive':sum(r['rating']==1 for r in feedback),
                'negative':sum(r['rating']==-1 for r in feedback),'feedback':feedback[:50],
                'daily':list(daily.values())}

    async def delete_chat(self, user_id, chat_id):
        async with self.connect() as db:
            await db.execute("DELETE FROM chats WHERE id=? AND user_id=?", (chat_id,user_id))
            await db.commit()

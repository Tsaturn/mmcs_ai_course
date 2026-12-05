from dataclasses import dataclass
import os
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

@dataclass
class Settings:
    runtime: Path = ROOT / ".runtime"
    api_key: str = ""
    base_url: str = "https://api.openai.com/v1"
    model: str = "gpt-5-mini"
    embedding_model: str = "text-embedding-3-small"
    cookie_secure: bool = False
    concurrency: int = 4
    turn_timeout: int = 120
    qdrant_url: str = ""
    qdrant_key: str = ""
    admin_emails: tuple[str, ...] = ()
    input_price: float = 0
    output_price: float = 0
    embedding_price: float = 0

    @classmethod
    def from_env(cls):
        return cls(api_key=os.getenv("OPENAI_API_KEY", ""),
                   base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
                   model=os.getenv("MODEL", "gpt-5-mini"),
                   embedding_model=os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"),
                   cookie_secure=os.getenv("COOKIE_SECURE", "false").lower() == "true",
                   concurrency=max(1, min(16, int(os.getenv("MAX_CONCURRENT_RUNS", "4")))),
                   turn_timeout=max(10, int(os.getenv("TURN_TIMEOUT_SECONDS", "120"))),
                   qdrant_url=os.getenv("QDRANT_URL", ""), qdrant_key=os.getenv("QDRANT_API_KEY", ""),
                   admin_emails=tuple(e.strip().lower() for e in os.getenv('ADMIN_EMAILS', '').split(',') if e.strip()),
                   input_price=max(0, float(os.getenv('MODEL_INPUT_RUB_PER_MILLION', '0'))),
                   output_price=max(0, float(os.getenv('MODEL_OUTPUT_RUB_PER_MILLION', '0'))),
                   embedding_price=max(0, float(os.getenv('EMBEDDING_RUB_PER_MILLION', '0'))))

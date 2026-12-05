import os
import sys
if __name__ == "__main__":
    if hasattr(sys.stdout,"reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    from app.config import Settings
    import uvicorn
    uvicorn.run("app.main:create_app",factory=True,host=os.getenv("APP_HOST","127.0.0.1"),
                port=int(os.getenv("APP_PORT","8002")),log_level="info")

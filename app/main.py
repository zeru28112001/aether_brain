from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import _scheduler, router


@asynccontextmanager
async def lifespan(app: FastAPI):
    _scheduler.start()
    try:
        yield
    finally:
        _scheduler.stop()


app = FastAPI(title="AETHER", version="0.1.0", lifespan=lifespan)
# Local dashboard (Aether_Remote) may run on another port.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5173",
        "http://localhost:5173",
        "http://127.0.0.1:3000",
        "http://localhost:3000",
    ],
    allow_origin_regex=r"^https?://(127\.0\.0\.1|localhost)(:\d+)?$",
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(router)

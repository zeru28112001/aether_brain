from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes import _scheduler, router


@asynccontextmanager
async def lifespan(app: FastAPI):
    _scheduler.start()
    try:
        yield
    finally:
        _scheduler.stop()


app = FastAPI(title="AETHER", version="0.1.0", lifespan=lifespan)
app.include_router(router)

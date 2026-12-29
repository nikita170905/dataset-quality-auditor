import asyncio
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from routers import chat, full_audit, tabular, text
from services.text_service import get_embedding_model
from storage import (
    expire_old_uploads,
    get_max_upload_size_bytes,
    get_upload_ttl_seconds,
)

# Setup core logging parameters
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Handles hot startup sequences to pre-warm structural machine learning models

    before routing network connections.
    """
    logger.info("Pre-warming embedding model...")
    get_max_upload_size_bytes()
    get_upload_ttl_seconds()
    cleanup_task = asyncio.create_task(_expire_uploads_periodically())
    try:
        await asyncio.to_thread(expire_old_uploads)
        await asyncio.to_thread(get_embedding_model)
        logger.info("Embedding model ready and cached in RAM successfully.")
    except Exception as e:
        logger.error(f"Failed to pre-warm embedding model on startup: {e}", exc_info=True)
    try:
        yield
    finally:
        cleanup_task.cancel()
        try:
            await cleanup_task
        except asyncio.CancelledError:
            pass


async def _expire_uploads_periodically() -> None:
    while True:
        await asyncio.sleep(60)
        await asyncio.to_thread(expire_old_uploads)

app = FastAPI(
    title="Multimodal Dataset Auditor", 
    version="0.1.0",
    lifespan=lifespan
)

# CORS allowlist — must include every origin the frontend is actually served
# from. Vite increments the port (5173, 5174, ...) when a dev server is already
# listening, so a running instance on 5173 pushes a second one to 5174.
CORS_ALLOWED_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:5174",
    "http://127.0.0.1:5174",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/", include_in_schema=False)
def root() -> dict[str, str]:
    return {"message": "Dataset Quality Auditor backend is running."}

# Mount existing core architectural pipeline routes
app.include_router(tabular.router, prefix="/api")
app.include_router(text.router, prefix="/api")
app.include_router(full_audit.router, prefix="/api")
app.include_router(chat.router, prefix="/api")
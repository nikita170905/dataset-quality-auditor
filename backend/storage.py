from __future__ import annotations

import asyncio
import inspect
import logging
import os
import time
from contextlib import asynccontextmanager, contextmanager
from functools import wraps
from threading import RLock
from typing import Callable, Iterable, Optional
from uuid import uuid4

from fastapi.responses import StreamingResponse

logger = logging.getLogger(__name__)

DEFAULT_MAX_UPLOAD_SIZE_BYTES = 20 * 1024 * 1024
DEFAULT_UPLOAD_TTL_SECONDS = 24 * 60 * 60


class UploadSizeLimitExceeded(ValueError):
    def __init__(self, size_bytes: int, maximum_bytes: int) -> None:
        self.size_bytes = size_bytes
        self.maximum_bytes = maximum_bytes
        super().__init__(
            f"Upload size {size_bytes} bytes exceeds the {maximum_bytes}-byte limit"
        )


class _StoredUpload:
    def __init__(self, content: bytes, now: float) -> None:
        self.content = content
        self.last_accessed_at = now
        self.active_audits = 0


_store: dict[str, _StoredUpload] = {}
_lock = RLock()
_now = time.monotonic
_index_expirer: Callable[[str], None] | None = None
_pending_index_cleanup: set[str] = set()


def get_max_upload_size_bytes() -> int:
    value = int(os.getenv("MAX_UPLOAD_SIZE_BYTES", DEFAULT_MAX_UPLOAD_SIZE_BYTES))
    if value < 1:
        raise ValueError("MAX_UPLOAD_SIZE_BYTES must be positive")
    return value


def get_upload_ttl_seconds() -> int:
    value = int(os.getenv("UPLOAD_TTL_SECONDS", DEFAULT_UPLOAD_TTL_SECONDS))
    if value < 1:
        raise ValueError("UPLOAD_TTL_SECONDS must be positive")
    return value


def _expire_locked(now: float) -> list[str]:
    ttl = get_upload_ttl_seconds()
    expired_ids = [
        file_id
        for file_id, upload in _store.items()
        if upload.active_audits == 0 and now - upload.last_accessed_at >= ttl
    ]
    for file_id in expired_ids:
        del _store[file_id]
        _pending_index_cleanup.add(file_id)
    return expired_ids


def _expire_indexes() -> None:
    with _lock:
        expirer = _index_expirer
        pending = tuple(_pending_index_cleanup)
    if expirer is None:
        return

    for file_id in pending:
        try:
            expirer(file_id)
        except Exception:
            logger.exception("Failed to expire search index for file_id=%s", file_id)
        else:
            with _lock:
                _pending_index_cleanup.discard(file_id)


def register_index_expirer(expirer: Callable[[str], None]) -> None:
    global _index_expirer
    with _lock:
        _index_expirer = expirer
    _expire_indexes()


def expire_old_uploads() -> list[str]:
    """Remove expired, inactive uploads and their registered search indexes."""
    with _lock:
        expired_ids = _expire_locked(_now())
    _expire_indexes()
    return expired_ids


def store_file_bytes(file_bytes: bytes) -> str:
    """Store raw file bytes with a generated UUID, enforcing the configured limit."""
    maximum_bytes = get_max_upload_size_bytes()
    if len(file_bytes) > maximum_bytes:
        raise UploadSizeLimitExceeded(len(file_bytes), maximum_bytes)

    expire_old_uploads()
    file_id = str(uuid4())
    with _lock:
        _store[file_id] = _StoredUpload(file_bytes, _now())
    return file_id


def get_file_bytes(file_id: str) -> Optional[bytes]:
    """Return stored file bytes, refreshing retention on access."""
    expire_old_uploads()
    with _lock:
        upload = _store.get(file_id)
        if upload is None:
            return None
        upload.last_accessed_at = _now()
        return upload.content


@contextmanager
def lease_file_ids(file_ids: Iterable[str | None]):
    """Keep referenced uploads and indexes alive throughout active audit work."""
    leased_ids = _acquire_file_ids(file_ids)
    try:
        yield
    finally:
        _release_file_ids(leased_ids)


def _acquire_file_ids(file_ids: Iterable[str | None]) -> list[str]:
    unique_ids = {file_id for file_id in file_ids if file_id}
    expire_old_uploads()
    with _lock:
        leased_ids = [file_id for file_id in unique_ids if file_id in _store]
        now = _now()
        for file_id in leased_ids:
            upload = _store[file_id]
            upload.active_audits += 1
            upload.last_accessed_at = now
    return leased_ids


def _release_file_ids(leased_ids: Iterable[str]) -> None:
    with _lock:
        for file_id in leased_ids:
            upload = _store.get(file_id)
            if upload is not None:
                upload.active_audits -= 1
    expire_old_uploads()


@asynccontextmanager
async def async_lease_file_ids(file_ids: Iterable[str | None]):
    leased_ids = await asyncio.to_thread(_acquire_file_ids, tuple(file_ids))
    try:
        yield
    finally:
        await asyncio.to_thread(_release_file_ids, leased_ids)


def audit_file_lease(file_ids_for_arguments: Callable[[dict], Iterable[str | None]]):
    """Lease uploads while an audit handler runs, including streamed responses."""
    def decorate(handler):
        signature = inspect.signature(handler)

        @wraps(handler)
        async def wrapped(*args, **kwargs):
            bound = signature.bind(*args, **kwargs)
            file_ids = tuple(file_ids_for_arguments(bound.arguments))
            if not file_ids:
                return await handler(*args, **kwargs)

            async with async_lease_file_ids(file_ids):
                response = await handler(*args, **kwargs)
                if not isinstance(response, StreamingResponse):
                    return response

            body_iterator = response.body_iterator

            async def leased_body_iterator():
                async with async_lease_file_ids(file_ids):
                    async for chunk in body_iterator:
                        yield chunk

            response.body_iterator = leased_body_iterator()
            return response

        return wrapped

    return decorate

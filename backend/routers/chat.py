import asyncio

from fastapi import APIRouter, HTTPException, status

from schemas.chat_schemas import ChatRequest, ChatResponse
from services.rag_service import search_dataset
from storage import audit_file_lease, expire_old_uploads

router = APIRouter(tags=["Chat"])


@router.post("/chat", response_model=ChatResponse)
@audit_file_lease(lambda arguments: (arguments["request"].file_id,))
async def chat_with_dataset(request: ChatRequest) -> ChatResponse:
    """Search the indexed dataset for rows relevant to a natural-language query."""
    if not request.query.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Query cannot be empty.",
        )

    await asyncio.to_thread(expire_old_uploads)
    matches = await asyncio.to_thread(
        search_dataset,
        request.file_id,
        request.query,
        request.top_k,
    )
    return ChatResponse(matches=matches)

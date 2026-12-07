from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from app.agent.engine import ConversationAgent
from app.agent.llm import LLMClient, build_llm_client
from app.core.config import get_settings
from app.db.session import get_db_session

router = APIRouter(prefix="/api/chat", tags=["chat-simulator"])


def get_llm_client() -> LLMClient:
    return build_llm_client(get_settings())


class StartSessionRequest(BaseModel):
    caller_phone: str | None = None
    language: str = "ar"


class SendMessageRequest(BaseModel):
    message: str


@router.post("/sessions")
async def start_chat_session(
    body: StartSessionRequest | None = None,
    session: AsyncSession = Depends(get_db_session),
    llm_client: LLMClient = Depends(get_llm_client),
):
    req = body or StartSessionRequest()
    agent = ConversationAgent(session, llm_client)
    call_log, order, greeting = await agent.start_session(
        channel="text_sim",
        caller_phone=req.caller_phone,
        initial_language=req.language,
    )
    return {
        "session_id": call_log.session_id,
        "order_number": order.order_number,
        "greeting": greeting,
    }


@router.post("/sessions/{session_id}/message")
async def send_chat_message(
    session_id: str,
    body: SendMessageRequest,
    session: AsyncSession = Depends(get_db_session),
    llm_client: LLMClient = Depends(get_llm_client),
):
    agent = ConversationAgent(session, llm_client)
    try:
        result = await agent.handle_user_message(session_id, body.message)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    return {
        "session_id": result.session_id,
        "reply": result.reply,
        "language": result.language,
        "call_status": result.call_status,
        "tool_calls_executed": result.tool_calls_executed,
        "order": result.order,
    }


@router.get("/sessions/{session_id}")
async def get_chat_session(
    session_id: str,
    session: AsyncSession = Depends(get_db_session),
    llm_client: LLMClient = Depends(get_llm_client),
):
    agent = ConversationAgent(session, llm_client)
    try:
        return await agent.get_session_state(session_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

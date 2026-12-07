import json
import uuid
from dataclasses import dataclass
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.agent.llm import LLMClient
from app.agent.prompt import (
    build_initial_greeting,
    build_system_prompt,
    detect_language,
)
from app.agent.tools import TOOL_DEFINITIONS, OrderToolbox
from app.db.models import CallLog, Order, Restaurant
from app.menu.service import get_primary_restaurant


@dataclass
class AgentTurnResult:
    session_id: str
    reply: str
    language: str
    tool_calls_executed: list[dict[str, Any]]
    order: dict[str, Any]
    call_status: str


class ConversationAgent:
    def __init__(
        self, session: AsyncSession, llm_client: LLMClient, max_tool_steps: int = 8
    ) -> None:
        self.session = session
        self.llm = llm_client
        self.max_tool_steps = max_tool_steps

    async def start_session(
        self,
        channel: str = "text_sim",
        caller_phone: str | None = None,
        initial_language: str = "ar",
    ) -> tuple[CallLog, Order, str]:
        restaurant = await get_primary_restaurant(self.session)
        session_id = uuid.uuid4().hex[:16]
        greeting = build_initial_greeting(restaurant, language=initial_language)

        call_log = CallLog(
            session_id=session_id,
            restaurant_id=restaurant.id,
            channel=channel,
            caller_phone=caller_phone,
            language_detected=initial_language,
            status="active",
            transcript_json=[{"role": "assistant", "content": greeting}],
        )
        self.session.add(call_log)
        await self.session.flush()

        order_number = f"ORD-{uuid.uuid4().hex[:6].upper()}"
        order = Order(
            order_number=order_number,
            restaurant_id=restaurant.id,
            call_log_id=call_log.id,
            status="draft",
            customer_phone=caller_phone,
            currency=restaurant.currency,
        )
        self.session.add(order)
        await self.session.commit()
        await self.session.refresh(call_log)
        await self.session.refresh(order)
        return call_log, order, greeting

    async def _load_session_entities(self, session_id: str) -> tuple[Restaurant, CallLog, Order]:
        stmt = select(CallLog).where(CallLog.session_id == session_id)
        call_log = (await self.session.execute(stmt)).scalar_one_or_none()
        if call_log is None:
            raise ValueError(f"Session '{session_id}' not found.")

        restaurant = await get_primary_restaurant(self.session)
        order_stmt = (
            select(Order)
            .where(Order.call_log_id == call_log.id)
            .options(selectinload(Order.items))
            .execution_options(populate_existing=True)
            .order_by(Order.id.desc())
        )
        order = (await self.session.execute(order_stmt)).scalars().first()
        if order is None:
            raise ValueError(f"Order for session '{session_id}' not found.")
        return restaurant, call_log, order

    async def handle_user_message(self, session_id: str, user_message: str) -> AgentTurnResult:
        restaurant, call_log, order = await self._load_session_entities(session_id)
        lang = detect_language(user_message)
        call_log.language_detected = lang

        transcript: list[dict[str, Any]] = list(call_log.transcript_json or [])
        transcript.append({"role": "user", "content": user_message})

        toolbox = OrderToolbox(self.session, restaurant, call_log, order)
        executed_tools: list[dict[str, Any]] = []
        final_reply = ""

        for _ in range(self.max_tool_steps):
            system_prompt = build_system_prompt(restaurant, toolbox.order)
            llm_resp = await self.llm.generate(
                system_prompt=system_prompt,
                messages=transcript,
                tools=TOOL_DEFINITIONS,
            )

            if llm_resp.tool_calls:
                assistant_msg: dict[str, Any] = {
                    "role": "assistant",
                    "content": llm_resp.content or "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                            },
                            **(
                                {"thought_signature": tc.thought_signature}
                                if tc.thought_signature
                                else {}
                            ),
                        }
                        for tc in llm_resp.tool_calls
                    ],
                }
                transcript.append(assistant_msg)

                for tc in llm_resp.tool_calls:
                    result = await toolbox.execute(tc.name, tc.arguments)
                    executed_tools.append(
                        {"name": tc.name, "arguments": tc.arguments, "result": result}
                    )
                    transcript.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "name": tc.name,
                            "content": json.dumps(result, ensure_ascii=False),
                        }
                    )
                continue

            final_reply = (llm_resp.content or "").strip()
            transcript.append({"role": "assistant", "content": final_reply})
            break
        else:
            final_reply = (
                "ممكن لحظة واحدة؟ حصل تأخير بسيط، تحب أوصلك بحد من الفريق؟"
                if lang == "ar"
                else "Sorry, I had trouble completing that step. Would you like a staff member to call you?"
            )
            transcript.append({"role": "assistant", "content": final_reply})

        call_log.transcript_json = transcript
        await self.session.commit()
        await self.session.refresh(call_log)
        order_summary = await toolbox._serialize_order()

        return AgentTurnResult(
            session_id=session_id,
            reply=final_reply,
            language=lang,
            tool_calls_executed=executed_tools,
            order=order_summary,
            call_status=call_log.status,
        )

    async def get_session_state(self, session_id: str) -> dict[str, Any]:
        restaurant, call_log, order = await self._load_session_entities(session_id)
        toolbox = OrderToolbox(self.session, restaurant, call_log, order)
        return {
            "session_id": call_log.session_id,
            "channel": call_log.channel,
            "status": call_log.status,
            "language_detected": call_log.language_detected,
            "caller_phone": call_log.caller_phone,
            "transcript": call_log.transcript_json,
            "order": await toolbox._serialize_order(),
        }

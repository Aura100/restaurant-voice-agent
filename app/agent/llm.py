import asyncio
import base64
import json
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

from app.core.config import Settings


@dataclass
class LLMToolCall:
    id: str
    name: str
    arguments: dict[str, Any]
    thought_signature: str | None = None


@dataclass
class LLMResponse:
    content: str | None = None
    tool_calls: list[LLMToolCall] = field(default_factory=list)


class LLMClient(Protocol):
    async def generate(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> LLMResponse: ...


class OpenAILLMClient:
    def __init__(self, api_key: str, model: str = "gpt-4o-mini") -> None:
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required when LLM_PROVIDER=openai")
        from openai import AsyncOpenAI

        self._client = AsyncOpenAI(api_key=api_key)
        self._model = model

    async def generate(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> LLMResponse:
        full_messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            *messages,
        ]
        response = await self._client.chat.completions.create(
            model=self._model,
            messages=full_messages,  # type: ignore[arg-type]
            tools=tools,  # type: ignore[arg-type]
            temperature=0.3,
        )
        choice = response.choices[0].message
        parsed_calls: list[LLMToolCall] = []
        for tc in choice.tool_calls or []:
            raw_args = tc.function.arguments or "{}"
            parsed_calls.append(
                LLMToolCall(
                    id=tc.id,
                    name=tc.function.name,
                    arguments=json.loads(raw_args),
                )
            )
        return LLMResponse(content=choice.content, tool_calls=parsed_calls)


class GeminiLLMClient:
    def __init__(self, api_key: str, model: str = "gemini-3.5-flash-lite") -> None:
        if not api_key:
            raise ValueError("GEMINI_API_KEY is required when LLM_PROVIDER=gemini")
        from google import genai

        self._client = genai.Client(api_key=api_key)
        self._model = model

    async def generate(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> LLMResponse:
        from google.genai import types

        declarations = []
        for tool in tools:
            fn = tool["function"]
            declarations.append(
                types.FunctionDeclaration(
                    name=fn["name"],
                    description=fn.get("description", ""),
                    parameters=fn.get("parameters"),
                )
            )
        gemini_tools = [types.Tool(function_declarations=declarations)]

        contents: list[types.Content] = []
        tool_id_to_name: dict[str, str] = {}
        for msg in messages:
            role = msg["role"]
            if role == "user":
                contents.append(
                    types.Content(role="user", parts=[types.Part.from_text(text=msg["content"])])
                )
            elif role == "assistant":
                parts: list[types.Part] = []
                if msg.get("content"):
                    parts.append(types.Part.from_text(text=msg["content"]))
                for tc in msg.get("tool_calls", []):
                    fn = tc["function"]
                    tool_id_to_name[tc["id"]] = fn["name"]
                    args = (
                        json.loads(fn["arguments"])
                        if isinstance(fn["arguments"], str)
                        else fn["arguments"]
                    )
                    sig_b64 = tc.get("thought_signature")
                    sig_bytes = base64.b64decode(sig_b64) if sig_b64 else None
                    parts.append(
                        types.Part(
                            function_call=types.FunctionCall(name=fn["name"], args=args),
                            thought_signature=sig_bytes,
                        )
                    )
                if parts:
                    contents.append(types.Content(role="model", parts=parts))
            elif role == "tool":
                fn_name = msg.get("name") or tool_id_to_name.get(
                    msg.get("tool_call_id", ""), "tool"
                )
                payload = (
                    json.loads(msg["content"])
                    if isinstance(msg["content"], str)
                    else msg["content"]
                )
                contents.append(
                    types.Content(
                        role="user",
                        parts=[types.Part.from_function_response(name=fn_name, response=payload)],
                    )
                )

        from google.genai import errors as genai_errors

        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            tools=gemini_tools,
            temperature=0.3,
        )
        response = None
        for attempt in range(4):
            try:
                response = await self._client.aio.models.generate_content(
                    model=self._model,
                    contents=contents,
                    config=config,
                )
                break
            except (genai_errors.ServerError, genai_errors.ClientError) as exc:
                status_code = getattr(exc, "code", None)
                if status_code in (429, 500, 503, 504) and attempt < 3:
                    await asyncio.sleep(1.5 * (2**attempt))
                    continue
                raise
        assert response is not None

        text_parts: list[str] = []
        tool_calls: list[LLMToolCall] = []
        if response.candidates and response.candidates[0].content:
            for part in response.candidates[0].content.parts or []:
                if getattr(part, "text", None) and not getattr(part, "thought", False):
                    text_parts.append(part.text)
                fc = getattr(part, "function_call", None)
                if fc is not None:
                    raw_sig = getattr(part, "thought_signature", None)
                    sig_b64 = base64.b64encode(raw_sig).decode("ascii") if raw_sig else None
                    tool_calls.append(
                        LLMToolCall(
                            id=f"call_{uuid.uuid4().hex[:12]}",
                            name=fc.name,
                            arguments=dict(fc.args or {}),
                            thought_signature=sig_b64,
                        )
                    )
        return LLMResponse(
            content=" ".join(text_parts).strip() if text_parts else None,
            tool_calls=tool_calls,
        )


class ScriptedMockLLMClient:
    """Deterministic scripted LLM client for automated dialogue tests."""

    def __init__(
        self,
        responses: list[LLMResponse]
        | Callable[[str, list[dict[str, Any]]], Awaitable[LLMResponse] | LLMResponse],
    ) -> None:
        self._responses = list(responses) if isinstance(responses, list) else None
        self._callback = None if isinstance(responses, list) else responses

    async def generate(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> LLMResponse:
        if self._callback is not None:
            result = self._callback(system_prompt, messages)
            if hasattr(result, "__await__"):
                return await result  # type: ignore[misc]
            return result  # type: ignore[return-value]
        if not self._responses:
            return LLMResponse(content="Mock response queue exhausted.")
        return self._responses.pop(0)


class InteractiveDemoLLMClient:
    """Offline fallback when LLM_PROVIDER=mock without API keys."""

    async def generate(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> LLMResponse:
        last_msg = messages[-1]
        if last_msg["role"] == "tool":
            tool_res = json.loads(last_msg["content"])
            if "matches" in tool_res and tool_res["matches"]:
                m = tool_res["matches"][0]
                if not m["available"]:
                    alt = m.get("alternative")
                    if alt:
                        return LLMResponse(
                            content=(
                                f"للأسف {m['name_ar']} مش متاح دلوقتي، "
                                f"بس متاح عندنا {alt['name_ar']} بسعر {alt['base_price']} جنيه. تحب أضيفه؟"
                            )
                        )
                    return LLMResponse(content=f"للأسف {m['name_ar']} غير متاح حالياً.")
                return LLMResponse(
                    content=f"متاح عندنا {m['name_ar']} وسعره يبدأ من {m['base_price']} جنيه. تحب تضيف كام واحد؟"
                )
            return LLMResponse(content=f"تم التنفيذ: {json.dumps(tool_res, ensure_ascii=False)}")

        user_text = str(last_msg.get("content", "")).strip()
        lower = user_text.lower()
        is_ar = any("\u0600" <= c <= "\u06ff" for c in user_text)

        if any(k in lower for k in ["human", "robot", "ai", "بشري", "إنسان", "انسان", "روبوت"]):
            return LLMResponse(
                content=(
                    "أنا المساعد الذكي لمطعم مشويات المحروسة، مش موظف بشري، وتحت أمرك في طلبك."
                    if is_ar
                    else "I am El-Mahrusa Grill's virtual assistant, not a human. How can I help with your order?"
                )
            )
        if any(
            k in lower
            for k in [
                "شاورما",
                "shawarma",
                "كفتة",
                "kofta",
                "حواوشي",
                "hawawshi",
                "ريش",
                "lamb",
                "مانجو",
                "mango",
            ]
        ):
            return LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id=f"mock_{uuid.uuid4().hex[:8]}",
                        name="check_menu_item",
                        arguments={"query": user_text},
                    )
                ]
            )
        return LLMResponse(
            content=(
                "أنا في وضع المحاكاة بدون مفتاح API. جرّب تسأل عن شاورما فراخ أو كفتة أو ريش ضاني، "
                "أو فعّل LLM_PROVIDER=openai أو gemini في ملف .env للمحادثة الكاملة."
                if is_ar
                else "Running in offline mock mode. Try asking about chicken shawarma, kofta, or lamb chops, "
                "or set LLM_PROVIDER=openai or gemini in .env for full AI conversation."
            )
        )


def build_llm_client(settings: Settings) -> LLMClient:
    if settings.llm_provider == "openai":
        return OpenAILLMClient(api_key=settings.openai_api_key, model=settings.openai_model)
    if settings.llm_provider == "gemini":
        return GeminiLLMClient(api_key=settings.gemini_api_key, model=settings.gemini_model)
    return InteractiveDemoLLMClient()

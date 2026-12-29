import asyncio
import json
import sys
from pathlib import Path

# Allow running directly as `python scripts/cli_chat.py`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.agent.engine import ConversationAgent
from app.agent.llm import build_llm_client
from app.core.config import get_settings
from app.db.session import AsyncSessionLocal, init_db
from app.menu.loader import load_menu_file, sync_menu_to_db


async def main() -> None:
    settings = get_settings()
    await init_db()
    menu_cfg = load_menu_file(settings.resolved_menu_path)
    async with AsyncSessionLocal() as session:
        await sync_menu_to_db(session, menu_cfg)
        llm_client = build_llm_client(settings)
        agent = ConversationAgent(session, llm_client)

        lang = input("Starting language [ar/en] (default ar): ").strip().lower() or "ar"
        call_log, order, greeting = await agent.start_session(
            channel="text_sim",
            caller_phone="+201000000000",
            initial_language=lang,
        )
        print(
            f"\n[Session: {call_log.session_id} | Order: {order.order_number} | Provider: {settings.llm_provider}]"
        )
        print(f"Agent: {greeting}\n")
        print("Type '/order' to inspect current order, '/quit' to exit.\n")

        while True:
            try:
                user_msg = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nBye!")
                break
            if not user_msg:
                continue
            if user_msg == "/quit":
                break
            if user_msg == "/order":
                state = await agent.get_session_state(call_log.session_id)
                print(json.dumps(state["order"], indent=2, ensure_ascii=False))
                continue

            result = await agent.handle_user_message(call_log.session_id, user_msg)
            if result.tool_calls_executed:
                names = [t["name"] for t in result.tool_calls_executed]
                print(f"  [tools: {', '.join(names)}]")
            print(f"Agent: {result.reply}\n")
            if result.call_status in ("completed", "cancelled", "escalated"):
                print(f"[Call status is now '{result.call_status}']")
                print(json.dumps(result.order, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    if "--voice" in sys.argv:
        from scripts.cli_voice import run_interactive_or_live

        asyncio.run(run_interactive_or_live(mode="interactive", lang="ar", enable_audio_out=True))
    else:
        asyncio.run(main())

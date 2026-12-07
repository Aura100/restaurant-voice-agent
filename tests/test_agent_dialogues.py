from httpx import AsyncClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.agent.engine import ConversationAgent
from app.agent.llm import LLMResponse, LLMToolCall, ScriptedMockLLMClient
from app.agent.prompt import build_system_prompt
from app.db.models import EscalationRequest, Order
from app.menu.service import get_primary_restaurant


async def test_egyptian_arabic_delivery_dialogue_end_to_end(db_session: AsyncSession) -> None:
    scripted = ScriptedMockLLMClient(
        [
            # Turn 1: user asks for kofta -> check menu, then ask size
            LLMResponse(
                tool_calls=[
                    LLMToolCall(id="c1", name="check_menu_item", arguments={"query": "كفتة"})
                ]
            ),
            LLMResponse(content="تحت أمرك يا فندم. تحب الكفتة ربع كيلو ولا نص كيلو ولا كيلو؟"),
            # Turn 2: user picks half kilo -> add_item, ask delivery/pickup
            LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id="c2",
                        name="add_item",
                        arguments={"sku": "kofta_plate", "quantity": 1, "size": "نص كيلو"},
                    )
                ]
            ),
            LLMResponse(
                content="تمام، ضفت نص كيلو كفتة بـ ٣٦٠ جنيه. الطلب توصيل ولا استلام من المطعم؟"
            ),
            # Turn 3: user gives delivery details -> set_delivery_details + get_order_summary -> readback
            LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id="c3",
                        name="set_delivery_details",
                        arguments={
                            "order_type": "delivery",
                            "customer_name": "أحمد",
                            "customer_phone": "01099887766",
                            "delivery_address": "15 شارع مكرم عبيد، مدينة نصر",
                        },
                    ),
                    LLMToolCall(id="c4", name="get_order_summary", arguments={}),
                ]
            ),
            LLMResponse(
                content=(
                    "ملخص طلبك: نص كيلو كفتة مشوية بـ ٣٦٠ جنيه، وتوصيل لمدينة نصر ٢٥ جنيه، "
                    "الإجمالي ٣٨٥ جنيه. أأكد الطلب على كده؟"
                )
            ),
            # Turn 4: user says yes -> confirm_order
            LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id="c5", name="confirm_order", arguments={"customer_confirmed": True}
                    )
                ]
            ),
            LLMResponse(content="تم تأكيد طلبك بنجاح وبعتناه للمطبخ. شرفتنا في مشويات المحروسة!"),
        ]
    )

    agent = ConversationAgent(db_session, scripted)
    call_log, order, greeting = await agent.start_session(initial_language="ar")
    assert "مشويات المحروسة" in greeting

    t1 = await agent.handle_user_message(call_log.session_id, "عايز أطلب كفتة مشوية")
    assert t1.language == "ar"
    assert "ربع" in t1.reply

    t2 = await agent.handle_user_message(call_log.session_id, "نص كيلو")
    assert t2.order["subtotal"] == 360.0

    t3 = await agent.handle_user_message(
        call_log.session_id, "توصيل، اسمي أحمد رقمي 01099887766 وعنواني 15 مكرم عبيد مدينة نصر"
    )
    assert t3.order["delivery_fee"] == 25.0
    assert t3.order["total"] == 385.0
    assert t3.order["status"] == "draft"

    t4 = await agent.handle_user_message(call_log.session_id, "أيوه تمام أكد الطلب")
    assert t4.order["status"] == "confirmed"
    assert t4.call_status == "completed"


async def test_english_pickup_with_modification_and_unavailable_alternative(
    db_session: AsyncSession,
) -> None:
    scripted = ScriptedMockLLMClient(
        [
            # Turn 1: asks for lamb chops (unavailable)
            LLMResponse(
                tool_calls=[
                    LLMToolCall(id="e1", name="check_menu_item", arguments={"query": "lamb chops"})
                ]
            ),
            LLMResponse(
                content="Sorry, grilled lamb chops are unavailable right now. Would you like charcoal beef kofta instead?"
            ),
            # Turn 2: orders 2 regular shawarma + fries
            LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id="e2",
                        name="add_item",
                        arguments={"sku": "chicken_shawarma", "quantity": 2, "size": "regular"},
                    ),
                    LLMToolCall(
                        id="e3",
                        name="add_item",
                        arguments={"sku": "french_fries", "quantity": 1, "size": "large"},
                    ),
                ]
            ),
            LLMResponse(
                content="Added two regular chicken shawarmas and one large fries. Pickup or delivery?"
            ),
            # Turn 3: changes mind: remove fries, update shawarma to 1, pickup details
            LLMResponse(
                tool_calls=[
                    LLMToolCall(id="e4", name="remove_item", arguments={"sku": "french_fries"}),
                    LLMToolCall(
                        id="e5",
                        name="update_item",
                        arguments={"sku": "chicken_shawarma", "quantity": 1},
                    ),
                    LLMToolCall(
                        id="e6",
                        name="set_delivery_details",
                        arguments={
                            "order_type": "pickup",
                            "customer_name": "Omar",
                            "customer_phone": "01055443322",
                        },
                    ),
                ]
            ),
            LLMResponse(
                content="Updated to 1 regular chicken shawarma for pickup, total 85 EGP. Should I confirm?"
            ),
            # Turn 4: yes
            LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id="e7", name="confirm_order", arguments={"customer_confirmed": True}
                    )
                ]
            ),
            LLMResponse(content="Your pickup order is confirmed!"),
        ]
    )

    agent = ConversationAgent(db_session, scripted)
    call_log, _, _ = await agent.start_session(initial_language="en")

    t1 = await agent.handle_user_message(call_log.session_id, "Do you have lamb chops?")
    assert "kofta" in t1.reply.lower()

    t2 = await agent.handle_user_message(
        call_log.session_id, "Okay give me 2 regular chicken shawarma and 1 large fries"
    )
    assert t2.order["subtotal"] == 235.0

    t3 = await agent.handle_user_message(
        call_log.session_id,
        "Actually remove the fries and make it 1 shawarma. Pickup for Omar, 01055443322",
    )
    assert t3.order["total"] == 85.0
    assert len(t3.order["items"]) == 1

    t4 = await agent.handle_user_message(call_log.session_id, "Yes, confirm please.")
    assert t4.order["status"] == "confirmed"


async def test_cancellation_and_escalation_dialogues(db_session: AsyncSession) -> None:
    # Cancellation dialogue
    cancel_llm = ScriptedMockLLMClient(
        [
            LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id="x1", name="add_item", arguments={"sku": "cola_can", "quantity": 2}
                    )
                ]
            ),
            LLMResponse(content="Added 2 cola cans."),
            LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id="x2", name="cancel_order", arguments={"reason": "Customer cancelled"}
                    )
                ]
            ),
            LLMResponse(content="No problem, your order has been cancelled."),
        ]
    )
    agent1 = ConversationAgent(db_session, cancel_llm)
    c1, _, _ = await agent1.start_session(initial_language="en")
    await agent1.handle_user_message(c1.session_id, "2 cola cans")
    res_cancel = await agent1.handle_user_message(c1.session_id, "Actually cancel the whole order")
    assert res_cancel.order["status"] == "cancelled"
    assert res_cancel.call_status == "cancelled"

    # Escalation dialogue (complaint)
    esc_llm = ScriptedMockLLMClient(
        [
            LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id="x3",
                        name="log_escalation_request",
                        arguments={
                            "reason": "complaint",
                            "summary": "Customer says yesterday's order was cold and wants a refund.",
                            "customer_phone": "01077778888",
                        },
                    )
                ]
            ),
            LLMResponse(content="أنا آسف جداً للي حصل. سجلت رقم حضرتك وهنكلمك من الإدارة فوراً."),
        ]
    )
    agent2 = ConversationAgent(db_session, esc_llm)
    c2, _, _ = await agent2.start_session(initial_language="ar")
    res_esc = await agent2.handle_user_message(
        c2.session_id, "أنا زعلان جداً الأكل امبارح جه بارد وعايز استرداد، رقمي 01077778888"
    )
    assert res_esc.call_status == "escalated"

    escs = list((await db_session.execute(select(EscalationRequest))).scalars().all())
    assert len(escs) == 1
    assert escs[0].reason == "complaint"


async def test_system_prompt_contains_all_rules_and_menu(db_session: AsyncSession) -> None:
    restaurant = await get_primary_restaurant(db_session)
    order = (await db_session.execute(select(Order))).scalars().first()
    prompt = build_system_prompt(restaurant, order)

    assert "virtual assistant" in prompt
    assert "NEVER invent menu items, prices, discounts, or delivery times" in prompt
    assert "confirm_order(customer_confirmed=True)" in prompt
    assert "NEVER ask for or store credit/debit card numbers" in prompt
    assert "chicken_shawarma" in prompt
    assert "lamb_chops" in prompt
    assert "UNAVAILABLE" in prompt


async def test_fastapi_endpoints_smoke(api_client: AsyncClient) -> None:
    h = await api_client.get("/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"

    menu = await api_client.get("/api/menu")
    assert menu.status_code == 200
    assert menu.json()["restaurant"]["slug"] == "el-mahrusa-grill"

    sess = await api_client.post("/api/chat/sessions", json={"language": "ar"})
    assert sess.status_code == 200
    session_id = sess.json()["session_id"]

    msg = await api_client.post(
        f"/api/chat/sessions/{session_id}/message",
        json={"message": "ريش ضاني"},
    )
    assert msg.status_code == 200
    assert "كفتة" in msg.json()["reply"]

    orders = await api_client.get("/api/orders")
    assert orders.status_code == 200
    assert orders.json()["count"] >= 1


async def test_web_ui_and_project_zip_download(api_client: AsyncClient) -> None:
    import io
    import zipfile

    page = await api_client.get("/")
    assert page.status_code == 200
    assert "El-Mahrusa Grill" in page.text

    dl = await api_client.get("/download/project.zip")
    assert dl.status_code == 200
    assert dl.headers["content-type"] == "application/zip"

    with zipfile.ZipFile(io.BytesIO(dl.content)) as zf:
        names = set(zf.namelist())
        assert "restaurant-voice-agent/pyproject.toml" in names
        assert "restaurant-voice-agent/app/main.py" in names
        assert "restaurant-voice-agent/.env" not in names
        assert not any("/.venv/" in n for n in names)

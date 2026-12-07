from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.agent.engine import ConversationAgent
from app.agent.llm import InteractiveDemoLLMClient
from app.agent.tools import OrderToolbox
from app.db.models import EscalationRequest
from app.menu.service import get_primary_restaurant


async def _new_toolbox(db_session: AsyncSession) -> OrderToolbox:
    agent = ConversationAgent(db_session, InteractiveDemoLLMClient())
    call_log, order, _ = await agent.start_session(caller_phone="+201012345678")
    restaurant = await get_primary_restaurant(db_session)
    return OrderToolbox(db_session, restaurant, call_log, order)


async def test_add_item_enforces_size_and_availability(db_session: AsyncSession) -> None:
    tb = await _new_toolbox(db_session)

    # Missing required size
    res_no_size = await tb.add_item(sku="chicken_shawarma", quantity=2)
    assert res_no_size["ok"] is False
    assert res_no_size["error"] == "size_required"
    assert len(res_no_size["available_sizes"]) == 2

    # Unavailable item returns alternative
    res_unavail = await tb.add_item(sku="lamb_chops", quantity=1, size="quarter")
    assert res_unavail["ok"] is False
    assert res_unavail["error"] == "item_unavailable"
    assert res_unavail["alternative"]["sku"] == "kofta_plate"

    # Valid add with size and paid option (115 + 20 = 135 * 2 = 270)
    res_ok = await tb.add_item(
        sku="chicken_shawarma",
        quantity=2,
        size="large",
        options=["extra_cheese", "spicy"],
    )
    assert res_ok["ok"] is True
    assert res_ok["order"]["subtotal"] == 270.0


async def test_update_remove_and_delivery_fee_calculation(db_session: AsyncSession) -> None:
    tb = await _new_toolbox(db_session)
    await tb.add_item(sku="beef_hawawshi", quantity=2, options=["extra_cheese"])
    # 95 + 25 = 120 * 2 = 240
    await tb.add_item(sku="cola_can", quantity=2)
    # + 50 => 290

    upd = await tb.update_item(sku="beef_hawawshi", quantity=1)
    assert upd["ok"] is True
    assert upd["order"]["subtotal"] == 170.0

    rem = await tb.remove_item(sku="cola_can", quantity=1)
    assert rem["ok"] is True
    assert rem["order"]["subtotal"] == 145.0

    deliv = await tb.set_delivery_details(
        order_type="delivery",
        customer_name="Ahmed",
        customer_phone="01012345678",
        delivery_address="10 Abbas El Akkad, Nasr City",
    )
    assert deliv["ok"] is True
    assert deliv["order"]["delivery_zone"] == "Nasr City"
    assert deliv["order"]["delivery_fee"] == 25.0
    assert deliv["order"]["total"] == 170.0

    # Switching to pickup resets delivery_fee to 0
    pickup = await tb.set_delivery_details(order_type="pickup")
    assert pickup["ok"] is True
    assert pickup["order"]["delivery_fee"] == 0.0
    assert pickup["order"]["total"] == 145.0


async def test_confirm_order_guardrails_and_cancel_and_escalation(db_session: AsyncSession) -> None:
    tb = await _new_toolbox(db_session)

    # Cannot confirm when customer_confirmed=False
    res1 = await tb.confirm_order(customer_confirmed=False)
    assert res1["ok"] is False
    assert res1["error"] == "confirmation_required"

    # Cannot confirm empty or incomplete order
    res2 = await tb.confirm_order(customer_confirmed=True)
    assert res2["ok"] is False
    assert res2["error"] == "missing_required_fields"
    assert "items" in res2["missing_fields"]

    # Complete details and confirm
    await tb.add_item(sku="tahini_salad", quantity=1)
    await tb.set_delivery_details(
        order_type="pickup",
        customer_name="Mona",
        customer_phone="01122334455",
    )
    confirmed = await tb.confirm_order(customer_confirmed=True)
    assert confirmed["ok"] is True
    assert confirmed["order"]["status"] == "confirmed"

    # Cancel a fresh order
    tb2 = await _new_toolbox(db_session)
    await tb2.add_item(sku="mint_lemonade", quantity=1)
    cancelled = await tb2.cancel_order(reason="Changed mind")
    assert cancelled["ok"] is True
    assert cancelled["order"]["status"] == "cancelled"

    # Escalation logging
    tb3 = await _new_toolbox(db_session)
    esc = await tb3.log_escalation_request(
        reason="large_group",
        summary="Customer wants catering for 60 people on Friday.",
        customer_name="Karim",
        customer_phone="01234567890",
    )
    assert esc["ok"] is True
    rows = list((await db_session.execute(select(EscalationRequest))).scalars().all())
    assert len(rows) == 1
    assert rows[0].reason == "large_group"

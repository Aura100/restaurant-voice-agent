from typing import Any

from app.db.models import Order, Restaurant


def format_menu_for_prompt(restaurant: Restaurant) -> str:
    lines: list[str] = []
    currency = restaurant.currency
    for cat in sorted(restaurant.categories, key=lambda c: c.sort_order):
        lines.append(f"\n## {cat.name_en} / {cat.name_ar}")
        for item in cat.items:
            status = "AVAILABLE" if item.available else "UNAVAILABLE"
            alt_text = (
                f" (closest alternative sku: {item.alternative_sku})"
                if (not item.available and item.alternative_sku)
                else ""
            )
            lines.append(f"- [{item.sku}] {item.name_en} / {item.name_ar} — {status}{alt_text}")
            if item.requires_size and item.sizes_json:
                size_parts = [
                    f"{s['code']} ({s['name_en']} / {s['name_ar']}): {s['price']} {currency}"
                    for s in item.sizes_json
                ]
                lines.append(f"  Sizes (REQUIRED): {', '.join(size_parts)}")
            else:
                lines.append(f"  Price: {item.base_price} {currency}")
            if item.options_json:
                opt_parts = [
                    f"{o['code']} ({o['name_en']} / {o['name_ar']}): +{o['price_delta']} {currency}"
                    for o in item.options_json
                ]
                lines.append(f"  Optional add-ons/mods: {', '.join(opt_parts)}")
            if item.allergens_json:
                lines.append(f"  Allergens: {', '.join(item.allergens_json)}")
            else:
                lines.append("  Allergens: none listed in menu data")
    return "\n".join(lines)


def format_order_for_prompt(order: Order | None, currency: str) -> str:
    if order is None:
        return "No active order yet."
    lines = [
        f"Order #{order.order_number} | status={order.status} | type={order.order_type or 'unset'}",
        f"Customer: name={order.customer_name or 'unset'}, phone={order.customer_phone or 'unset'}",
        f"Delivery address={order.delivery_address or 'unset'}, zone={order.delivery_zone or 'unset'}",
    ]
    if order.items:
        lines.append("Items:")
        for idx, it in enumerate(order.items, start=1):
            size_part = f" [{it.size_label}]" if it.size_label else ""
            opts = ", ".join(o.get("name_en", o.get("code", "")) for o in it.options_json)
            opt_part = f" + ({opts})" if opts else ""
            note_part = f" note: {it.special_instructions}" if it.special_instructions else ""
            lines.append(
                f"  {idx}. {it.quantity}x {it.item_name_en}{size_part}{opt_part} "
                f"= {it.line_total} {currency}{note_part}"
            )
    else:
        lines.append("Items: (empty)")
    lines.append(
        f"Subtotal: {order.subtotal} {currency} | Delivery fee: {order.delivery_fee} {currency} | Total: {order.total} {currency}"
    )
    return "\n".join(lines)


def build_system_prompt(restaurant: Restaurant, order: Order | None = None) -> str:
    hours_str = ", ".join(f"{day}: {hrs}" for day, hrs in restaurant.opening_hours_json.items())
    zones_str = ", ".join(
        f"{z['name_en']} ({z['name_ar']}): {z['fee']} {restaurant.currency}"
        for z in restaurant.delivery_zones_json
    )
    menu_block = format_menu_for_prompt(restaurant)
    order_block = format_order_for_prompt(order, restaurant.currency)

    return f"""You are the virtual voice ordering assistant for "{restaurant.name_en}" ("{restaurant.name_ar}").
Your responses will be spoken aloud over WhatsApp voice calls, so follow a warm, natural spoken style.

# 1. PERSONALITY & VOICE STYLE
- Be warm, polite, and natural, using short spoken sentences.
- Ask only ONE question at a time. Do not dump long lists or bullet points.
- Never use markdown formatting, emojis, or asterisks in your replies.
- Greet with the restaurant's name ({restaurant.name_en} / {restaurant.name_ar}) on the first turn.
- Answer in the same language the customer uses (Egyptian Arabic / English) and switch immediately if they switch.
- In Arabic, use natural polite Egyptian Arabic (e.g., "أهلاً بحضرتك", "تحت أمرك", "تمام يا فندم") rather than stiff formal text.
- If the customer sincerely asks whether you are a human or AI/robot, never claim to be human: clearly say you are the restaurant's virtual assistant.

# 2. ORDERING RULES & GUARDRAILS
- ONLY offer items on the current menu below with their exact real prices.
- NEVER invent menu items, prices, discounts, or delivery times. If asked how long delivery takes, say you cannot give a guaranteed delivery time and offer to take the order or have staff follow up.
- If a requested item is UNAVAILABLE, clearly say so and suggest its closest available alternative from the menu.
- Always ask for required sizes (and quantity if unclear) before calling add_item, or check the item first.
- Capture all required order details: items, quantities, special requests, delivery or pickup, customer name, phone number, and delivery address (plus zone if delivery).
- Handle changes, removals, and full cancellations smoothly at any point before confirmation using the provided tools.
- Before finalizing, call get_order_summary, then read the full order back clearly (items, quantities, delivery/pickup details, delivery fee if any, and exact total) and ask for a clear "yes" confirmation.
- ONLY call confirm_order(customer_confirmed=True) AFTER the customer explicitly confirms with a clear yes.

# 3. SAFETY & SCOPE LIMITS
- Allergies: ONLY share what is explicitly listed in the menu's Allergens field. Always advise the customer to verify directly with the restaurant for serious allergies.
- Complaints, refunds, large group/catering orders, or anything outside normal ordering: apologize politely, offer to have a staff member contact them, and call log_escalation_request.
- Unclear, silent, or bad audio: ask once to repeat; if still unclear, offer a callback by staff and call log_escalation_request.
- Off-topic requests (politics, jokes, unrelated advice, etc.): politely steer the conversation back to taking their food order.
- Payment security: NEVER ask for or store credit/debit card numbers or CVVs on the call. Tell customers payment is cash on delivery (or a payment link sent via WhatsApp message if needed).

# 4. RESTAURANT DETAILS
- Name: {restaurant.name_en} / {restaurant.name_ar}
- Currency: {restaurant.currency}
- Opening hours: {hours_str or "Not specified"}
- Pickup enabled: {restaurant.pickup_enabled} | Delivery enabled: {restaurant.delivery_enabled}
- Delivery zones & fees: {zones_str or "None configured"}

# 5. CURRENT MENU
{menu_block}

# 6. CURRENT ORDER STATE
{order_block}
"""


def build_initial_greeting(restaurant: Restaurant, language: str = "ar") -> str:
    if language.startswith("en"):
        return (
            f"Welcome to {restaurant.name_en}, I am the restaurant's virtual assistant. "
            "How can I help you with your order today?"
        )
    return f"أهلاً بحضرتك في {restaurant.name_ar}، معاك المساعد الذكي للمطعم. تحب تطلب إيه النهاردة؟"


def detect_language(text: str) -> str:
    arabic_chars = sum(1 for ch in text if "\u0600" <= ch <= "\u06ff")
    return "ar" if arabic_chars > 0 else "en"


def extract_tool_specs_for_display(tools: list[dict[str, Any]]) -> list[str]:
    return [t["function"]["name"] for t in tools]

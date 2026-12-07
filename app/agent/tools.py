from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.db.models import (
    CallLog,
    EscalationRequest,
    MenuItem,
    Order,
    OrderItem,
    Restaurant,
    utc_now,
)
from app.menu.service import (
    get_item_by_sku,
    resolve_delivery_zone,
    resolve_options,
    resolve_size,
    search_menu_items,
)

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "check_menu_item",
            "description": (
                "Search the restaurant menu for an item by Arabic or English name or SKU, "
                "checking availability, sizes, options, exact prices, allergens, and alternatives."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Item name or keyword in Arabic or English.",
                    }
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "add_item",
            "description": "Add a menu item to the customer's current draft order.",
            "parameters": {
                "type": "object",
                "properties": {
                    "sku": {
                        "type": "string",
                        "description": "The menu item SKU (e.g. 'chicken_shawarma', 'kofta_plate').",
                    },
                    "quantity": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "Quantity to add (default 1).",
                    },
                    "size": {
                        "type": "string",
                        "description": "Size code or name if the item requires a size (e.g. 'regular', 'large', 'quarter', 'half').",
                    },
                    "options": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional add-ons or modifiers (e.g. ['spicy', 'extra_cheese']).",
                    },
                    "special_instructions": {
                        "type": "string",
                        "description": "Free-text kitchen note if requested by customer.",
                    },
                },
                "required": ["sku", "quantity"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_item",
            "description": "Update quantity, size, options, or special instructions for an item already in the order.",
            "parameters": {
                "type": "object",
                "properties": {
                    "sku": {"type": "string", "description": "SKU of the item to update."},
                    "size": {"type": "string", "description": "Optional current or new size."},
                    "quantity": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "New total quantity for this item.",
                    },
                    "options": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Replacement list of option codes/names.",
                    },
                    "special_instructions": {"type": "string"},
                },
                "required": ["sku"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "remove_item",
            "description": "Remove an item (or reduce its quantity) from the current draft order.",
            "parameters": {
                "type": "object",
                "properties": {
                    "sku": {"type": "string", "description": "SKU of the item to remove."},
                    "size": {"type": "string", "description": "Optional size to disambiguate."},
                    "quantity": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "Optional quantity to remove; omit to remove the line completely.",
                    },
                },
                "required": ["sku"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_delivery_details",
            "description": "Set delivery or pickup mode and customer contact/address details.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_type": {
                        "type": "string",
                        "enum": ["delivery", "pickup"],
                        "description": "Whether the order is for delivery or pickup.",
                    },
                    "customer_name": {"type": "string"},
                    "customer_phone": {"type": "string"},
                    "delivery_address": {"type": "string"},
                    "delivery_zone": {
                        "type": "string",
                        "description": "District/zone name (e.g. 'Nasr City', 'مدينة نصر', 'Maadi').",
                    },
                    "notes": {"type": "string"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_order_summary",
            "description": "Get the exact itemized order summary, totals, and any missing fields before reading back to the customer.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "confirm_order",
            "description": (
                "Finalize and confirm the order. ONLY call this after reading back the full order "
                "with total and receiving an explicit 'yes' from the customer."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "customer_confirmed": {
                        "type": "boolean",
                        "description": "Must be true only when the customer explicitly said yes to the full order readback.",
                    }
                },
                "required": ["customer_confirmed"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "cancel_order",
            "description": "Cancel the current draft order if the customer asks to cancel.",
            "parameters": {
                "type": "object",
                "properties": {
                    "reason": {"type": "string"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "log_escalation_request",
            "description": (
                "Log a callback/staff escalation request for complaints, refunds, large group orders, "
                "repeated unclear speech, or allergy checks requiring staff."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "reason": {
                        "type": "string",
                        "enum": [
                            "complaint",
                            "refund",
                            "large_group",
                            "unclear_audio",
                            "allergy_inquiry",
                            "other",
                        ],
                    },
                    "summary": {"type": "string"},
                    "customer_name": {"type": "string"},
                    "customer_phone": {"type": "string"},
                },
                "required": ["reason", "summary"],
            },
        },
    },
]


class OrderToolbox:
    def __init__(
        self,
        session: AsyncSession,
        restaurant: Restaurant,
        call_log: CallLog,
        order: Order,
    ) -> None:
        self.session = session
        self.restaurant = restaurant
        self.call_log = call_log
        self.order = order

    async def _reload_order(self) -> Order:
        stmt = (
            select(Order)
            .where(Order.id == self.order.id)
            .options(selectinload(Order.items))
            .execution_options(populate_existing=True)
        )
        self.order = (await self.session.execute(stmt)).scalar_one()
        return self.order

    async def _recalculate_totals(self) -> None:
        await self._reload_order()
        subtotal = sum(item.line_total for item in self.order.items)
        self.order.subtotal = round(subtotal, 2)
        if self.order.order_type == "pickup":
            self.order.delivery_fee = 0.0
        self.order.total = round(self.order.subtotal + self.order.delivery_fee, 2)
        await self.session.commit()
        await self._reload_order()

    async def execute(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        handlers = {
            "check_menu_item": self.check_menu_item,
            "add_item": self.add_item,
            "update_item": self.update_item,
            "remove_item": self.remove_item,
            "set_delivery_details": self.set_delivery_details,
            "get_order_summary": self.get_order_summary,
            "confirm_order": self.confirm_order,
            "cancel_order": self.cancel_order,
            "log_escalation_request": self.log_escalation_request,
        }
        handler = handlers.get(name)
        if handler is None:
            return {"ok": False, "error": f"Unknown tool: {name}"}
        return await handler(**arguments)

    async def check_menu_item(self, query: str) -> dict[str, Any]:
        matches = await search_menu_items(self.session, query)
        if not matches:
            return {
                "ok": True,
                "found": False,
                "message": "No matching item found on the current menu.",
            }
        results = []
        for item in matches[:5]:
            alt_info = None
            if not item.available and item.alternative_sku:
                alt = await get_item_by_sku(self.session, item.alternative_sku)
                if alt and alt.available:
                    alt_info = {
                        "sku": alt.sku,
                        "name_en": alt.name_en,
                        "name_ar": alt.name_ar,
                        "base_price": alt.base_price,
                    }
            results.append(
                {
                    "sku": item.sku,
                    "name_en": item.name_en,
                    "name_ar": item.name_ar,
                    "available": item.available,
                    "base_price": item.base_price,
                    "currency": self.restaurant.currency,
                    "requires_size": item.requires_size,
                    "sizes": item.sizes_json,
                    "options": item.options_json,
                    "allergens": item.allergens_json,
                    "alternative": alt_info,
                }
            )
        return {"ok": True, "found": True, "matches": results}

    async def _resolve_item(self, sku: str) -> MenuItem | None:
        item = await get_item_by_sku(self.session, sku)
        if item is not None:
            return item
        matches = await search_menu_items(self.session, sku)
        if len(matches) == 1:
            return matches[0]
        return None

    async def add_item(
        self,
        sku: str,
        quantity: int = 1,
        size: str | None = None,
        options: list[str] | None = None,
        special_instructions: str | None = None,
    ) -> dict[str, Any]:
        if self.order.status != "draft":
            return {
                "ok": False,
                "error": f"Cannot modify order in status '{self.order.status}'.",
            }
        if quantity < 1:
            return {"ok": False, "error": "Quantity must be at least 1."}

        item = await self._resolve_item(sku)
        if item is None:
            return {"ok": False, "error": f"Menu item '{sku}' not found on current menu."}

        if not item.available:
            alt_data = None
            if item.alternative_sku:
                alt = await get_item_by_sku(self.session, item.alternative_sku)
                if alt and alt.available:
                    alt_data = {
                        "sku": alt.sku,
                        "name_en": alt.name_en,
                        "name_ar": alt.name_ar,
                        "base_price": alt.base_price,
                    }
            return {
                "ok": False,
                "error": "item_unavailable",
                "message": f"{item.name_en} ({item.name_ar}) is currently unavailable.",
                "alternative": alt_data,
            }

        resolved_size = None
        if item.requires_size:
            resolved_size = resolve_size(item, size)
            if resolved_size is None:
                return {
                    "ok": False,
                    "error": "size_required",
                    "message": f"Please ask the customer to choose a size for {item.name_en}.",
                    "available_sizes": [
                        {
                            "code": s["code"],
                            "name_en": s["name_en"],
                            "name_ar": s["name_ar"],
                            "price": s["price"],
                        }
                        for s in item.sizes_json
                    ],
                }
        elif size:
            resolved_size = resolve_size(item, size)

        matched_opts, unmatched_opts = resolve_options(item, options)
        if unmatched_opts:
            return {
                "ok": False,
                "error": "invalid_options",
                "message": f"Unknown options for {item.name_en}: {unmatched_opts}",
                "available_options": [
                    {
                        "code": o["code"],
                        "name_en": o["name_en"],
                        "name_ar": o["name_ar"],
                        "price_delta": o["price_delta"],
                    }
                    for o in item.options_json
                ],
            }

        base_unit = resolved_size["price"] if resolved_size else item.base_price
        options_delta = sum(o.get("price_delta", 0.0) for o in matched_opts)
        unit_price = round(base_unit + options_delta, 2)

        size_code = resolved_size["code"] if resolved_size else None
        size_label = (
            f"{resolved_size['name_en']} / {resolved_size['name_ar']}" if resolved_size else None
        )
        opt_codes = sorted(o["code"] for o in matched_opts)

        await self._reload_order()
        existing: OrderItem | None = None
        for oi in self.order.items:
            oi_codes = sorted(o["code"] for o in oi.options_json)
            if (
                oi.sku == item.sku
                and oi.size_code == size_code
                and oi_codes == opt_codes
                and (oi.special_instructions or "") == (special_instructions or "")
            ):
                existing = oi
                break

        if existing is not None:
            existing.quantity += quantity
            existing.line_total = round(existing.unit_price * existing.quantity, 2)
        else:
            oi = OrderItem(
                order_id=self.order.id,
                menu_item_id=item.id,
                sku=item.sku,
                item_name_en=item.name_en,
                item_name_ar=item.name_ar,
                size_code=size_code,
                size_label=size_label,
                options_json=matched_opts,
                quantity=quantity,
                unit_price=unit_price,
                line_total=round(unit_price * quantity, 2),
                special_instructions=special_instructions,
            )
            self.session.add(oi)

        await self.session.commit()
        await self._recalculate_totals()
        return {
            "ok": True,
            "added": {
                "sku": item.sku,
                "name_en": item.name_en,
                "name_ar": item.name_ar,
                "size": size_code,
                "quantity": quantity,
                "unit_price": unit_price,
            },
            "order": await self._serialize_order(),
        }

    async def update_item(
        self,
        sku: str,
        size: str | None = None,
        quantity: int | None = None,
        options: list[str] | None = None,
        special_instructions: str | None = None,
    ) -> dict[str, Any]:
        if self.order.status != "draft":
            return {"ok": False, "error": f"Cannot modify order in status '{self.order.status}'."}

        await self._reload_order()
        candidates = [oi for oi in self.order.items if oi.sku == sku]
        if not candidates:
            return {"ok": False, "error": f"Item '{sku}' is not in the current order."}

        target = candidates[0]
        menu_item = await get_item_by_sku(self.session, sku)
        if menu_item is None:
            return {"ok": False, "error": f"Menu item '{sku}' not found."}

        if size is not None:
            if len(candidates) > 1:
                for c in candidates:
                    if c.size_code == size:
                        target = c
                        break
            resolved = resolve_size(menu_item, size)
            if menu_item.requires_size and resolved is None:
                return {
                    "ok": False,
                    "error": "Invalid size.",
                    "available_sizes": menu_item.sizes_json,
                }
            if resolved is not None:
                target.size_code = resolved["code"]
                target.size_label = f"{resolved['name_en']} / {resolved['name_ar']}"

        if options is not None:
            matched_opts, unmatched = resolve_options(menu_item, options)
            if unmatched:
                return {"ok": False, "error": f"Unknown options: {unmatched}"}
            target.options_json = matched_opts

        if special_instructions is not None:
            target.special_instructions = special_instructions

        if quantity is not None:
            if quantity < 1:
                await self.session.delete(target)
                await self.session.commit()
                await self._recalculate_totals()
                return {"ok": True, "removed": sku, "order": await self._serialize_order()}
            target.quantity = quantity

        # Recompute unit price
        base_unit = menu_item.base_price
        if target.size_code:
            sz = resolve_size(menu_item, target.size_code)
            if sz:
                base_unit = sz["price"]
        opt_delta = sum(o.get("price_delta", 0.0) for o in target.options_json)
        target.unit_price = round(base_unit + opt_delta, 2)
        target.line_total = round(target.unit_price * target.quantity, 2)

        await self.session.commit()
        await self._recalculate_totals()
        return {"ok": True, "order": await self._serialize_order()}

    async def remove_item(
        self,
        sku: str,
        size: str | None = None,
        quantity: int | None = None,
    ) -> dict[str, Any]:
        if self.order.status != "draft":
            return {"ok": False, "error": f"Cannot modify order in status '{self.order.status}'."}

        await self._reload_order()
        candidates = [oi for oi in self.order.items if oi.sku == sku]
        if size and len(candidates) > 1:
            candidates = [oi for oi in candidates if oi.size_code == size]

        if not candidates:
            return {"ok": False, "error": f"Item '{sku}' is not in the current order."}

        target = candidates[0]
        if quantity is not None and quantity < target.quantity:
            target.quantity -= quantity
            target.line_total = round(target.unit_price * target.quantity, 2)
        else:
            await self.session.delete(target)

        await self.session.commit()
        await self._recalculate_totals()
        return {"ok": True, "removed_sku": sku, "order": await self._serialize_order()}

    async def set_delivery_details(
        self,
        order_type: str | None = None,
        customer_name: str | None = None,
        customer_phone: str | None = None,
        delivery_address: str | None = None,
        delivery_zone: str | None = None,
        notes: str | None = None,
    ) -> dict[str, Any]:
        if self.order.status != "draft":
            return {"ok": False, "error": f"Cannot modify order in status '{self.order.status}'."}

        if order_type is not None:
            if order_type == "delivery" and not self.restaurant.delivery_enabled:
                return {"ok": False, "error": "Delivery is currently disabled."}
            if order_type == "pickup" and not self.restaurant.pickup_enabled:
                return {"ok": False, "error": "Pickup is currently disabled."}
            self.order.order_type = order_type

        if customer_name is not None:
            self.order.customer_name = customer_name.strip()
        if customer_phone is not None:
            self.order.customer_phone = customer_phone.strip()
        if delivery_address is not None:
            self.order.delivery_address = delivery_address.strip()
        if notes is not None:
            self.order.notes = notes.strip()

        if self.order.order_type == "pickup":
            self.order.delivery_zone = None
            self.order.delivery_fee = 0.0
        elif self.order.order_type == "delivery":
            zone_lookup = delivery_zone or delivery_address
            matched_zone = resolve_delivery_zone(self.restaurant, zone_lookup)
            if matched_zone is not None:
                self.order.delivery_zone = matched_zone["name_en"]
                self.order.delivery_fee = float(matched_zone["fee"])
            elif delivery_zone is not None:
                return {
                    "ok": False,
                    "error": "unknown_delivery_zone",
                    "message": "Delivery zone not recognized.",
                    "supported_zones": [
                        {
                            "name_en": z["name_en"],
                            "name_ar": z["name_ar"],
                            "fee": z["fee"],
                        }
                        for z in self.restaurant.delivery_zones_json
                    ],
                }

        await self.session.commit()
        await self._recalculate_totals()
        return {"ok": True, "order": await self._serialize_order()}

    def _missing_fields_for_confirmation(self) -> list[str]:
        missing: list[str] = []
        if not self.order.items:
            missing.append("items")
        if not self.order.order_type:
            missing.append("order_type")
        if not self.order.customer_name:
            missing.append("customer_name")
        if not self.order.customer_phone:
            missing.append("customer_phone")
        if self.order.order_type == "delivery":
            if not self.order.delivery_address:
                missing.append("delivery_address")
            if self.restaurant.delivery_zones_json and not self.order.delivery_zone:
                missing.append("delivery_zone")
        return missing

    async def _serialize_order(self) -> dict[str, Any]:
        await self._reload_order()
        return {
            "order_number": self.order.order_number,
            "status": self.order.status,
            "order_type": self.order.order_type,
            "customer_name": self.order.customer_name,
            "customer_phone": self.order.customer_phone,
            "delivery_address": self.order.delivery_address,
            "delivery_zone": self.order.delivery_zone,
            "notes": self.order.notes,
            "items": [
                {
                    "sku": oi.sku,
                    "name_en": oi.item_name_en,
                    "name_ar": oi.item_name_ar,
                    "size_code": oi.size_code,
                    "size_label": oi.size_label,
                    "options": [o.get("name_en", o.get("code")) for o in oi.options_json],
                    "quantity": oi.quantity,
                    "unit_price": oi.unit_price,
                    "line_total": oi.line_total,
                    "special_instructions": oi.special_instructions,
                }
                for oi in self.order.items
            ],
            "subtotal": self.order.subtotal,
            "delivery_fee": self.order.delivery_fee,
            "total": self.order.total,
            "currency": self.order.currency,
            "missing_fields": self._missing_fields_for_confirmation(),
        }

    async def get_order_summary(self) -> dict[str, Any]:
        return {"ok": True, "order": await self._serialize_order()}

    async def confirm_order(self, customer_confirmed: bool) -> dict[str, Any]:
        if not customer_confirmed:
            return {
                "ok": False,
                "error": "confirmation_required",
                "message": "Read back the full order and total and ask the customer for a clear yes first.",
            }
        if self.order.status != "draft":
            return {"ok": False, "error": f"Order is already '{self.order.status}'."}

        await self._reload_order()
        missing = self._missing_fields_for_confirmation()
        if missing:
            return {
                "ok": False,
                "error": "missing_required_fields",
                "missing_fields": missing,
                "message": f"Cannot confirm order yet. Missing: {', '.join(missing)}.",
            }

        self.order.status = "confirmed"
        self.order.confirmed_at = utc_now()
        self.call_log.status = "completed"
        await self.session.commit()
        return {
            "ok": True,
            "message": f"Order {self.order.order_number} confirmed.",
            "order": await self._serialize_order(),
        }

    async def cancel_order(self, reason: str | None = None) -> dict[str, Any]:
        if self.order.status == "confirmed":
            return {
                "ok": False,
                "error": "already_confirmed",
                "message": "Order is already confirmed. Log a staff callback to cancel a confirmed order.",
            }
        self.order.status = "cancelled"
        if reason:
            self.order.notes = f"Cancelled: {reason}"
        self.call_log.status = "cancelled"
        await self.session.commit()
        return {"ok": True, "message": "Order cancelled.", "order": await self._serialize_order()}

    async def log_escalation_request(
        self,
        reason: str,
        summary: str,
        customer_name: str | None = None,
        customer_phone: str | None = None,
    ) -> dict[str, Any]:
        esc = EscalationRequest(
            call_log_id=self.call_log.id,
            reason=reason,
            customer_name=customer_name or self.order.customer_name,
            customer_phone=customer_phone
            or self.order.customer_phone
            or self.call_log.caller_phone,
            summary=summary,
        )
        self.session.add(esc)
        self.call_log.status = "escalated"
        await self.session.commit()
        await self.session.refresh(esc)
        return {
            "ok": True,
            "escalation_id": esc.id,
            "reason": esc.reason,
            "message": "Callback request logged for restaurant staff.",
        }

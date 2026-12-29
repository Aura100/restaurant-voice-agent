from fastapi import APIRouter, Depends, Query
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.db.models import CallLog, EscalationRequest, Order
from app.db.session import get_db_session

router = APIRouter(prefix="/api", tags=["orders-and-logs"])


@router.get("/orders")
async def list_orders(
    status: str | None = Query(default=None),
    session: AsyncSession = Depends(get_db_session),
):
    stmt = select(Order).options(selectinload(Order.items)).order_by(Order.created_at.desc())
    if status:
        stmt = stmt.where(Order.status == status)
    orders = list((await session.execute(stmt)).scalars().all())
    return {
        "count": len(orders),
        "orders": [
            {
                "order_number": o.order_number,
                "status": o.status,
                "order_type": o.order_type,
                "customer_name": o.customer_name,
                "customer_phone": o.customer_phone,
                "delivery_address": o.delivery_address,
                "delivery_zone": o.delivery_zone,
                "subtotal": o.subtotal,
                "delivery_fee": o.delivery_fee,
                "total": o.total,
                "currency": o.currency,
                "confirmed_at": o.confirmed_at,
                "items": [
                    {
                        "sku": it.sku,
                        "name_en": it.item_name_en,
                        "name_ar": it.item_name_ar,
                        "size_label": it.size_label,
                        "quantity": it.quantity,
                        "unit_price": it.unit_price,
                        "line_total": it.line_total,
                        "special_instructions": it.special_instructions,
                    }
                    for it in o.items
                ],
            }
            for o in orders
        ],
    }


@router.get("/call-logs")
async def list_call_logs(session: AsyncSession = Depends(get_db_session)):
    stmt = select(CallLog).order_by(CallLog.started_at.desc())
    logs = list((await session.execute(stmt)).scalars().all())
    return {
        "count": len(logs),
        "call_logs": [
            {
                "session_id": c.session_id,
                "channel": c.channel,
                "status": c.status,
                "language_detected": c.language_detected,
                "caller_phone": c.caller_phone,
                "started_at": c.started_at,
                "turns": len(c.transcript_json or []),
                "voice_metrics": (c.metadata_json or {}).get("voice_metrics"),
            }
            for c in logs
        ],
    }


@router.get("/escalations")
async def list_escalations(session: AsyncSession = Depends(get_db_session)):
    stmt = select(EscalationRequest).order_by(EscalationRequest.created_at.desc())
    items = list((await session.execute(stmt)).scalars().all())
    return {
        "count": len(items),
        "escalations": [
            {
                "id": e.id,
                "reason": e.reason,
                "customer_name": e.customer_name,
                "customer_phone": e.customer_phone,
                "summary": e.summary,
                "resolved": e.resolved,
                "created_at": e.created_at,
            }
            for e in items
        ],
    }

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.db.session import get_db_session
from app.menu.loader import load_menu_file, sync_menu_to_db
from app.menu.service import get_primary_restaurant, search_menu_items, set_item_availability

router = APIRouter(prefix="/api/menu", tags=["menu"])


class AvailabilityPatch(BaseModel):
    available: bool


@router.get("")
async def get_menu(session: AsyncSession = Depends(get_db_session)):
    restaurant = await get_primary_restaurant(session)
    return {
        "restaurant": {
            "slug": restaurant.slug,
            "name_en": restaurant.name_en,
            "name_ar": restaurant.name_ar,
            "currency": restaurant.currency,
            "pickup_enabled": restaurant.pickup_enabled,
            "delivery_enabled": restaurant.delivery_enabled,
            "opening_hours": restaurant.opening_hours_json,
            "delivery_zones": restaurant.delivery_zones_json,
        },
        "categories": [
            {
                "slug": cat.slug,
                "name_en": cat.name_en,
                "name_ar": cat.name_ar,
                "items": [
                    {
                        "sku": item.sku,
                        "name_en": item.name_en,
                        "name_ar": item.name_ar,
                        "base_price": item.base_price,
                        "available": item.available,
                        "requires_size": item.requires_size,
                        "sizes": item.sizes_json,
                        "options": item.options_json,
                        "allergens": item.allergens_json,
                        "alternative_sku": item.alternative_sku,
                    }
                    for item in cat.items
                ],
            }
            for cat in sorted(restaurant.categories, key=lambda c: c.sort_order)
        ],
    }


@router.get("/search")
async def search_menu(q: str, session: AsyncSession = Depends(get_db_session)):
    items = await search_menu_items(session, q)
    return {
        "query": q,
        "count": len(items),
        "items": [
            {
                "sku": it.sku,
                "name_en": it.name_en,
                "name_ar": it.name_ar,
                "base_price": it.base_price,
                "available": it.available,
            }
            for it in items
        ],
    }


@router.post("/reload")
async def reload_menu(session: AsyncSession = Depends(get_db_session)):
    settings = get_settings()
    menu_cfg = load_menu_file(settings.resolved_menu_path)
    restaurant = await sync_menu_to_db(session, menu_cfg)
    return {"status": "reloaded", "restaurant": restaurant.slug}


@router.patch("/items/{sku}/availability")
async def update_item_availability(
    sku: str,
    body: AvailabilityPatch,
    session: AsyncSession = Depends(get_db_session),
):
    item = await set_item_availability(session, sku, body.available)
    if item is None:
        raise HTTPException(status_code=404, detail=f"Menu item '{sku}' not found.")
    return {"sku": item.sku, "available": item.available}

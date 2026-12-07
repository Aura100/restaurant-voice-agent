import json
from pathlib import Path

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import MenuCategory, MenuItem, Restaurant
from app.menu.schemas import MenuConfigSchema


def load_menu_file(file_path: str | Path) -> MenuConfigSchema:
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Menu file not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    return MenuConfigSchema.model_validate(raw)


async def sync_menu_to_db(session: AsyncSession, menu_config: MenuConfigSchema) -> Restaurant:
    r_info = menu_config.restaurant
    stmt = select(Restaurant).where(Restaurant.slug == r_info.slug)
    restaurant = (await session.execute(stmt)).scalar_one_or_none()

    zones_dump = [z.model_dump() for z in r_info.delivery_zones]

    if restaurant is None:
        restaurant = Restaurant(
            slug=r_info.slug,
            name_en=r_info.name_en,
            name_ar=r_info.name_ar,
            currency=r_info.currency,
            phone=r_info.phone,
            pickup_enabled=r_info.pickup_enabled,
            delivery_enabled=r_info.delivery_enabled,
            opening_hours_json=r_info.opening_hours,
            delivery_zones_json=zones_dump,
        )
        session.add(restaurant)
        await session.flush()
    else:
        restaurant.name_en = r_info.name_en
        restaurant.name_ar = r_info.name_ar
        restaurant.currency = r_info.currency
        restaurant.phone = r_info.phone
        restaurant.pickup_enabled = r_info.pickup_enabled
        restaurant.delivery_enabled = r_info.delivery_enabled
        restaurant.opening_hours_json = r_info.opening_hours
        restaurant.delivery_zones_json = zones_dump
        # Replace categories/items cleanly while keeping restaurant ID intact
        cat_ids_stmt = select(MenuCategory.id).where(MenuCategory.restaurant_id == restaurant.id)
        cat_ids = list((await session.execute(cat_ids_stmt)).scalars().all())
        if cat_ids:
            await session.execute(delete(MenuItem).where(MenuItem.category_id.in_(cat_ids)))
        await session.execute(
            delete(MenuCategory).where(MenuCategory.restaurant_id == restaurant.id)
        )
        await session.flush()

    for cat_schema in menu_config.categories:
        cat = MenuCategory(
            restaurant_id=restaurant.id,
            slug=cat_schema.id,
            name_en=cat_schema.name_en,
            name_ar=cat_schema.name_ar,
            sort_order=cat_schema.sort_order,
        )
        session.add(cat)
        await session.flush()

        for item_schema in cat_schema.items:
            item = MenuItem(
                category_id=cat.id,
                sku=item_schema.sku,
                name_en=item_schema.name_en,
                name_ar=item_schema.name_ar,
                aliases_json=item_schema.aliases,
                description_en=item_schema.description_en,
                description_ar=item_schema.description_ar,
                base_price=item_schema.base_price,
                available=item_schema.available,
                requires_size=item_schema.requires_size,
                sizes_json=[s.model_dump() for s in item_schema.sizes],
                options_json=[o.model_dump() for o in item_schema.options],
                allergens_json=item_schema.allergens,
                alternative_sku=item_schema.alternative_sku,
            )
            session.add(item)

    await session.commit()
    await session.refresh(restaurant)
    return restaurant

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.menu.loader import load_menu_file, sync_menu_to_db
from app.menu.service import (
    get_item_by_sku,
    get_primary_restaurant,
    resolve_delivery_zone,
    resolve_options,
    resolve_size,
    search_menu_items,
    set_item_availability,
)


async def test_menu_load_and_idempotent_sync(db_session: AsyncSession) -> None:
    restaurant = await get_primary_restaurant(db_session)
    assert restaurant.slug == "el-mahrusa-grill"
    assert restaurant.currency == "EGP"
    assert len(restaurant.categories) == 4

    # Syncing again should preserve restaurant id and category count
    menu_cfg = load_menu_file(get_settings().resolved_menu_path)
    restaurant2 = await sync_menu_to_db(db_session, menu_cfg)
    assert restaurant2.id == restaurant.id
    loaded = await get_primary_restaurant(db_session)
    assert len(loaded.categories) == 4


async def test_bilingual_egyptian_arabic_and_english_search(db_session: AsyncSession) -> None:
    # Egyptian spelling variations (ة vs ه, ى vs ي)
    ar_matches = await search_menu_items(db_session, "كفته")
    assert ar_matches and ar_matches[0].sku == "kofta_plate"

    ar_hawawshi = await search_menu_items(db_session, "حواوشى")
    assert ar_hawawshi and ar_hawawshi[0].sku == "beef_hawawshi"

    en_matches = await search_menu_items(db_session, "chicken shawarma")
    assert en_matches and en_matches[0].sku == "chicken_shawarma"


async def test_size_option_and_zone_resolution(db_session: AsyncSession) -> None:
    restaurant = await get_primary_restaurant(db_session)
    kofta = await get_item_by_sku(db_session, "kofta_plate")
    assert kofta is not None

    sz = resolve_size(kofta, "نص كيلو")
    assert sz is not None
    assert sz["code"] == "half"
    assert sz["price"] == 360.0

    opts, unmatched = resolve_options(kofta, ["حراق", "طحينه زياده"])
    assert not unmatched
    assert {o["code"] for o in opts} == {"spicy", "extra_tahini"}

    zone = resolve_delivery_zone(restaurant, "شارع عباس العقاد، مدينه نصر")
    assert zone is not None
    assert zone["name_en"] == "Nasr City"
    assert zone["fee"] == 25.0


async def test_toggle_item_availability(db_session: AsyncSession) -> None:
    updated = await set_item_availability(db_session, "beef_hawawshi", False)
    assert updated is not None
    assert updated.available is False

    restored = await set_item_availability(db_session, "beef_hawawshi", True)
    assert restored is not None
    assert restored.available is True

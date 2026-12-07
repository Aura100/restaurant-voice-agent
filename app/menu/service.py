import re
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.db.models import MenuCategory, MenuItem, Restaurant

_ARABIC_DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670]")


def normalize_text(text: str) -> str:
    """Normalize English and Egyptian Arabic text for reliable matching."""
    text = text.strip().lower()
    text = _ARABIC_DIACRITICS_RE.sub("", text)
    replacements = {
        "أ": "ا",
        "إ": "ا",
        "آ": "ا",
        "ى": "ي",
        "ة": "ه",
        "ؤ": "و",
        "ئ": "ي",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    return " ".join(text.split())


async def get_primary_restaurant(session: AsyncSession) -> Restaurant:
    stmt = (
        select(Restaurant)
        .options(selectinload(Restaurant.categories).selectinload(MenuCategory.items))
        .execution_options(populate_existing=True)
        .order_by(Restaurant.id.asc())
    )
    restaurant = (await session.execute(stmt)).scalar_one_or_none()
    if restaurant is None:
        raise ValueError("No restaurant loaded in database.")
    return restaurant


async def get_item_by_sku(session: AsyncSession, sku: str) -> MenuItem | None:
    stmt = select(MenuItem).where(MenuItem.sku == sku)
    return (await session.execute(stmt)).scalar_one_or_none()


async def set_item_availability(
    session: AsyncSession, sku: str, available: bool
) -> MenuItem | None:
    item = await get_item_by_sku(session, sku)
    if item is None:
        return None
    item.available = available
    await session.commit()
    await session.refresh(item)
    return item


async def search_menu_items(session: AsyncSession, query: str) -> list[MenuItem]:
    norm_q = normalize_text(query)
    if not norm_q:
        return []

    stmt = select(MenuItem).order_by(MenuItem.id.asc())
    all_items = list((await session.execute(stmt)).scalars().all())

    scored: list[tuple[int, MenuItem]] = []
    q_tokens = set(norm_q.split())

    for item in all_items:
        candidates = [item.sku, item.name_en, item.name_ar, *item.aliases_json]
        best_score = 0
        for cand in candidates:
            norm_c = normalize_text(cand)
            if norm_q == norm_c:
                best_score = max(best_score, 100)
            elif norm_q in norm_c or norm_c in norm_q:
                best_score = max(best_score, 75)
            else:
                c_tokens = set(norm_c.split())
                overlap = len(q_tokens & c_tokens)
                if overlap > 0:
                    best_score = max(best_score, 40 + overlap * 10)
        if best_score > 0:
            scored.append((best_score, item))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [item for _, item in scored]


def resolve_size(item: MenuItem, size_query: str | None) -> dict[str, Any] | None:
    if not item.sizes_json:
        return None
    if not size_query:
        return None
    norm_q = normalize_text(size_query)
    for size in item.sizes_json:
        candidates = [size["code"], size["name_en"], size["name_ar"], *size.get("aliases", [])]
        for cand in candidates:
            if norm_q == normalize_text(cand):
                return size
    for size in item.sizes_json:
        candidates = [size["code"], size["name_en"], size["name_ar"], *size.get("aliases", [])]
        for cand in candidates:
            norm_c = normalize_text(cand)
            if norm_q in norm_c or norm_c in norm_q:
                return size
    return None


def resolve_options(
    item: MenuItem, option_queries: list[str] | None
) -> tuple[list[dict[str, Any]], list[str]]:
    """Returns (matched_option_dicts, unmatched_option_strings)."""
    if not option_queries:
        return [], []
    matched: list[dict[str, Any]] = []
    seen_codes: set[str] = set()
    unmatched: list[str] = []

    for q in option_queries:
        norm_q = normalize_text(q)
        found: dict[str, Any] | None = None
        for opt in item.options_json:
            candidates = [opt["code"], opt["name_en"], opt["name_ar"], *opt.get("aliases", [])]
            if any(norm_q == normalize_text(c) or norm_q in normalize_text(c) for c in candidates):
                found = opt
                break
        if found is not None:
            if found["code"] not in seen_codes:
                seen_codes.add(found["code"])
                matched.append(found)
        else:
            unmatched.append(q)
    return matched, unmatched


def resolve_delivery_zone(
    restaurant: Restaurant, zone_or_address: str | None
) -> dict[str, Any] | None:
    if not zone_or_address:
        return None
    norm_input = normalize_text(zone_or_address)
    for zone in restaurant.delivery_zones_json:
        candidates = [zone["name_en"], zone["name_ar"], *zone.get("aliases", [])]
        for cand in candidates:
            norm_c = normalize_text(cand)
            if norm_c and (norm_c == norm_input or norm_c in norm_input or norm_input in norm_c):
                return zone
    return None

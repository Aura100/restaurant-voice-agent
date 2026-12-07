from pydantic import BaseModel, Field


class DeliveryZoneSchema(BaseModel):
    name_en: str
    name_ar: str
    aliases: list[str] = Field(default_factory=list)
    fee: float = Field(ge=0.0)


class RestaurantInfoSchema(BaseModel):
    slug: str
    name_en: str
    name_ar: str
    currency: str = "EGP"
    phone: str = ""
    pickup_enabled: bool = True
    delivery_enabled: bool = True
    opening_hours: dict[str, str] = Field(default_factory=dict)
    delivery_zones: list[DeliveryZoneSchema] = Field(default_factory=list)


class ItemSizeSchema(BaseModel):
    code: str
    name_en: str
    name_ar: str
    aliases: list[str] = Field(default_factory=list)
    price: float = Field(gt=0.0)


class ItemOptionSchema(BaseModel):
    code: str
    name_en: str
    name_ar: str
    aliases: list[str] = Field(default_factory=list)
    price_delta: float = Field(ge=0.0, default=0.0)


class MenuItemSchema(BaseModel):
    sku: str
    name_en: str
    name_ar: str
    aliases: list[str] = Field(default_factory=list)
    description_en: str = ""
    description_ar: str = ""
    base_price: float = Field(gt=0.0)
    available: bool = True
    alternative_sku: str | None = None
    requires_size: bool = False
    sizes: list[ItemSizeSchema] = Field(default_factory=list)
    options: list[ItemOptionSchema] = Field(default_factory=list)
    allergens: list[str] = Field(default_factory=list)


class MenuCategorySchema(BaseModel):
    id: str
    name_en: str
    name_ar: str
    sort_order: int = 0
    items: list[MenuItemSchema] = Field(default_factory=list)


class MenuConfigSchema(BaseModel):
    restaurant: RestaurantInfoSchema
    categories: list[MenuCategorySchema]

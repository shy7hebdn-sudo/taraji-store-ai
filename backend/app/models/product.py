from pydantic import BaseModel
from typing import Optional
from datetime import datetime
from enum import Enum


class ProductCategory(str, Enum):
    JERSEY      = "jersey"
    TRAINING    = "training"
    ACCESSORIES = "accessories"
    FOOTWEAR    = "footwear"
    LIFESTYLE   = "lifestyle"


class SizeStock(BaseModel):
    size:     str
    quantity: int   = 0


class ColorVariant(BaseModel):
    color:      str
    hex:        Optional[str]  = None
    images:     list[str]      = []
    sizes:      list[SizeStock] = []


class ProductBase(BaseModel):
    name:        str
    description: Optional[str]  = None
    category:    ProductCategory
    price:       float
    brand:       Optional[str]   = None
    season:      Optional[str]   = None
    is_active:   bool            = True
    tags:        list[str]       = []
    product_url: Optional[str]   = None


class ProductCreate(ProductBase):
    variants: list[ColorVariant] = []


class ProductResponse(ProductBase):
    id:         str
    variants:   list[ColorVariant] = []
    created_at: datetime
    updated_at: datetime

    total_stock: Optional[int] = None

# app/models/post.py
from pydantic import BaseModel
from typing import Optional
from datetime import datetime
from enum import Enum


class PostSource(str, Enum):
    FACEBOOK  = "facebook"
    INSTAGRAM = "instagram"
    TIKTOK    = "tiktok"


class PostResponse(BaseModel):
    id:             str
    source:         PostSource
    post_url:       Optional[str]  = None
    product_url:    Optional[str]  = None
    text:           Optional[str]  = None
    author:         Optional[str]  = None
    author_id:      Optional[str]  = None
    likes_count:    Optional[int]  = 0
    comments_count: Optional[int]  = 0
    shares_count:   Optional[int]  = 0
    published_at:   Optional[datetime] = None
    imported_by:    Optional[str]  = None
    imported_at:    Optional[datetime] = None
    has_product:    bool           = False
    # ── Media fields ──────────────────────────────────────────────────────────
    thumbnail_url:  Optional[str]  = None
    image_url:      Optional[str]  = None
    video_url:      Optional[str]  = None
    media_type:     Optional[str]  = None   # "image" | "video" | None

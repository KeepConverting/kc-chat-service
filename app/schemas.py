"""The request contract agreed on 21 Dec (plan tab "3. Chat service and sessions")."""

from typing import Literal

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    # First part of the store's URL, unique per brand. Used instead of a brand id.
    brandDomain: str = Field(min_length=1, max_length=255)
    # External e-commerce product id (Shopify or Salla): the only id the widget sees.
    productId: str = Field(min_length=1, max_length=64)
    # Created by the front-end and kept in sessionStorage. Any value is accepted.
    sessionId: str = Field(min_length=1, max_length=128)
    language: Literal["en", "ar"]
    message: str = Field(min_length=1, max_length=2000)

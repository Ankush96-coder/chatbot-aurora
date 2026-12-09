"""Request/response models for the HTTP API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class ChatRequest(BaseModel):
    content: str = Field(min_length=1, max_length=100_000)

    @field_validator("content")
    @classmethod
    def _strip(cls, v: str) -> str:
        v = v.replace("\x00", "").strip()
        if not v:
            raise ValueError("message must not be empty")
        return v


class CreateConversation(BaseModel):
    title: str | None = Field(default=None, max_length=80)


class RenameConversation(BaseModel):
    title: str = Field(min_length=1, max_length=80)


class FeedbackRequest(BaseModel):
    rating: Literal["up", "down"]
    comment: str | None = Field(default=None, max_length=2000)


class ConversationOut(BaseModel):
    id: str
    title: str
    created_at: float
    updated_at: float


class ErrorOut(BaseModel):
    error: str
    message: str
    request_id: str | None = None

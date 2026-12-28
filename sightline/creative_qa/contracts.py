"""Versioned inputs shared by the technical checker and API."""

from typing import Literal
from unicodedata import normalize
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

MAX_BYTES = 50 * 1024 * 1024
MAX_REFERENCE_BYTES = 5 * 1024 * 1024
MAX_SECONDS = 95
BUNDLE = "creative-cpu-3"
PREVIOUS_BUNDLE = "creative-cpu-2"
LEGACY_BUNDLE = "technical-cpu-1"


class Brief(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    width: int | None = Field(default=None, ge=16, le=1920, strict=True)
    height: int | None = Field(default=None, ge=16, le=1920, strict=True)
    min_seconds: float = Field(default=1, ge=0, le=90)
    max_seconds: float = Field(default=90, gt=0, le=90)
    require_audio: bool = True
    audio_stream: int = Field(default=0, ge=0, le=7, strict=True)
    black_seconds: float = Field(default=0.5, ge=0.25, le=30)
    freeze_seconds: float = Field(default=1.5, ge=0.5, le=30)
    silence_seconds: float = Field(default=1.5, ge=0.5, le=30)
    product_reference_ids: list[UUID] = Field(default_factory=list, max_length=8)
    transcribe_speech: bool = False
    speech_language: Literal["auto", "en", "hi"] = "auto"
    required_speech_text: list[str] = Field(default_factory=list, max_length=20)
    ocr_language: Literal["eng", "hin", "eng+hin"] = "eng"
    required_on_screen_text: list[str] = Field(default_factory=list, max_length=20)
    forbidden_on_screen_text: list[str] = Field(default_factory=list, max_length=20)
    minimum_product_reveal_seconds: float | None = Field(
        default=None, ge=0.5, le=30
    )
    reframe_safe_margin: float | None = Field(default=None, ge=0, le=0.45)
    max_caption_overlap_seconds: float | None = Field(default=None, ge=0, le=30)
    caption_region_top: float = Field(default=0.65, ge=0, le=1)
    check_lip_sync: bool = False

    @model_validator(mode="after")
    def ranges(self):
        if self.min_seconds > self.max_seconds:
            raise ValueError("Minimum duration exceeds maximum duration")
        if (self.width is None) != (self.height is None):
            raise ValueError("Enter both dimensions or leave both blank")
        if self.required_speech_text and not self.transcribe_speech:
            raise ValueError("Enable speech transcription to check required phrases")
        if (
            self.minimum_product_reveal_seconds is not None
            or self.reframe_safe_margin is not None
            or self.max_caption_overlap_seconds is not None
        ) and not self.product_reference_ids:
            raise ValueError("Movement checks require an approved product reference")
        if self.check_lip_sync and not self.require_audio:
            raise ValueError("Lip-sync checks require the selected audio track")
        return self

    @field_validator(
        "required_speech_text",
        "required_on_screen_text",
        "forbidden_on_screen_text",
    )
    @classmethod
    def clean_phrases(cls, values):
        phrases = [normalize("NFKC", value).strip() for value in values]
        if any(not value for value in phrases):
            raise ValueError("Text checks cannot contain blank phrases")
        if len({value.casefold() for value in phrases}) != len(phrases):
            raise ValueError("Text checks cannot contain duplicate phrases")
        return phrases

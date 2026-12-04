from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class AppConfig(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="OMNILOCAL_", extra="forbid")

    cache_dir: Path = Field(
        default_factory=lambda: Path.home() / ".cache" / "omnilocal"
    )
    max_file_size_mb: int = Field(default=10, gt=0)
    fallback_chunk_lines: int = Field(default=60, gt=0)
    fallback_overlap_lines: int = Field(default=10, ge=0)
    pdf_max_image_dim: int = Field(default=1024, gt=0)
    ignored_dirs: tuple[str, ...] = (
        ".git",
        ".venv",
        "venv",
        "node_modules",
        "__pycache__",
        ".mypy_cache",
        ".pytest_cache",
        "dist",
        "build",
    )

    embedding_batch_size: int = Field(default=16, gt=0)
    text_pooling: Literal["cls", "mean"] = "cls"
    text_max_length: int = Field(default=512, gt=0)
    vision_model_family: Literal["chinese-clip", "siglip"] = "chinese-clip"
    vision_image_size: int | None = Field(default=None, gt=0)
    vision_text_max_length: int | None = Field(default=None, gt=0)
    vision_embedding_dim: int | None = Field(default=None, gt=0)

    @field_validator("cache_dir")
    @classmethod
    def normalize_cache_dir(cls, path: Path) -> Path:
        return path.expanduser()

    @model_validator(mode="after")
    def check_overlap(self) -> AppConfig:
        if self.fallback_overlap_lines >= self.fallback_chunk_lines:
            raise ValueError(
                "fallback_overlap_lines must be smaller than fallback_chunk_lines"
            )
        return self

    @classmethod
    def from_yaml(cls, path: Path) -> AppConfig:
        data: object = yaml.safe_load(path.read_text(encoding="utf-8"))
        if data is None:
            return cls()
        if not isinstance(data, dict) or any(not isinstance(key, str) for key in data):
            raise ValueError("configuration must be a mapping with string keys")
        return cls(**data)

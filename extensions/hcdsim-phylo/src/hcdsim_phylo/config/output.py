from pathlib import Path

from pydantic import Field, field_validator

from .base import BaseConfig


class OutputConfig(BaseConfig):
    """Output location for a single simulation."""

    outdir: Path = Field(default=Path("output"))

    @field_validator("outdir", mode="before")
    @classmethod
    def _validate_path(cls, value: object) -> object:
        if isinstance(value, (str, Path)) and (value == "" or "\0" in str(value)):
            raise ValueError("outdir must be a non-empty path without null characters")
        return value

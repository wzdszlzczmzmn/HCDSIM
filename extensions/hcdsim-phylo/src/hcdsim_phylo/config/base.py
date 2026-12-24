from pydantic import BaseModel, ConfigDict


class BaseConfig(BaseModel):
    """Base class for configuration models."""

    model_config = ConfigDict(
        extra="forbid",
        validate_default=True,
        validate_assignment=True,
    )

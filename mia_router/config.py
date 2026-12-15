"""Validated TOML routing policy."""

import re
import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .speech import fits_speech_queue

DEFAULT_POLICY_PATH = Path(__file__).with_name("default.toml")
LOCAL_POLICY_PATH = Path("router.toml")


class SettingsModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        allow_inf_nan=False,
        str_strip_whitespace=True,
        hide_input_in_errors=True,
    )


class Model(SettingsModel):
    provider: Literal[
        "openai", "gemini", "anthropic", "deepseek", "hermes", "compatible"
    ] = "openai"
    base_url: str | None = None
    api_key_env: str | None = Field(default=None, pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")

    @property
    def supports_client_tools(self):
        return self.provider != "hermes"

    @model_validator(mode="after")
    def endpoint(self):
        if self.provider == "compatible" and not (self.base_url and self.api_key_env):
            raise ValueError("Compatible endpoints require base_url and api_key_env")
        if self.base_url and not self.api_key_env:
            raise ValueError("A custom base_url requires an explicit api_key_env")
        return self

    name: str = Field(min_length=1, max_length=128)
    input_usd_per_million: float | None = Field(default=None, ge=0)
    output_usd_per_million: float | None = Field(default=None, ge=0)
    max_completion_tokens: int = Field(ge=64, le=4096)
    reasoning_effort: Literal["minimal", "low", "medium", "high", "none"] | None = None


class Policy(SettingsModel):
    turn_timeout_ms: int = Field(ge=100, le=29000)
    fast_timeout_ms: int = Field(gt=0)
    strong_timeout_ms: int = Field(gt=0)
    max_words: int = Field(ge=1, le=2000)
    max_tool_rounds: int = Field(ge=1, le=4)
    max_calls_per_round: int = Field(ge=1, le=4)
    escalate_on_insufficient_context: bool
    fallback: str = Field(min_length=1, max_length=400)
    clarification: str = Field(min_length=1, max_length=400)
    complexity_patterns: tuple[str, ...]
    context_patterns: tuple[str, ...]
    tool_patterns: dict[str, tuple[str, ...]]
    fast: Model
    strong: Model

    @field_validator("fallback", "clarification")
    @classmethod
    def speakable_message(cls, text):
        if not fits_speech_queue(text):
            raise ValueError("Message exceeds the speech queue capacity")
        return text

    @field_validator("complexity_patterns", "context_patterns", "tool_patterns")
    @classmethod
    def valid_regexes(cls, value):
        patterns = (
            (p for group in value.values() for p in group)
            if isinstance(value, dict)
            else value
        )
        for pattern in patterns:
            try:
                if not pattern.strip():
                    raise ValueError("Routing patterns must be non-empty")
                re.compile(pattern)
            except re.error as exc:
                raise ValueError(f"Invalid routing pattern: {exc}") from exc
        return value

    @model_validator(mode="after")
    def budget(self):
        if max(self.fast_timeout_ms, self.strong_timeout_ms) > self.turn_timeout_ms:
            raise ValueError("Agent deadlines must fit within the whole-turn budget")
        return self


MODEL_ENV_FIELDS = {
    "PROVIDER": "provider",
    "MODEL": "name",
    "BASE_URL": "base_url",
    "API_KEY_ENV": "api_key_env",
    "REASONING_EFFORT": "reasoning_effort",
    "MAX_COMPLETION_TOKENS": "max_completion_tokens",
    "INPUT_USD_PER_MILLION": "input_usd_per_million",
    "OUTPUT_USD_PER_MILLION": "output_usd_per_million",
}
OPTIONAL_MODEL_FIELDS = {"base_url", "api_key_env", "reasoning_effort"}


def load_policy(
    path: Path | None = None, *, model_env: Mapping[str, str] | None = None
) -> Policy:
    with (path or DEFAULT_POLICY_PATH).open("rb") as config:
        values = tomllib.load(config)
    if model_env:
        for route in ("fast", "strong"):
            model = values.get(route)
            if not isinstance(model, dict):
                continue
            overrides = {}
            for suffix, field in MODEL_ENV_FIELDS.items():
                key = f"MIA_{route.upper()}_{suffix}"
                if key in model_env:
                    value = model_env[key].strip()
                    overrides[field] = (
                        None if field in OPTIONAL_MODEL_FIELDS and not value else value
                    )

            provider = model.get("provider", "openai")
            provider_changed = overrides.get("provider", provider) != provider
            endpoint_changed = overrides.get(
                "base_url", model.get("base_url")
            ) != model.get("base_url")
            if (
                provider_changed
                or endpoint_changed
                or overrides.get("name", model.get("name")) != model.get("name")
            ):
                model.pop("input_usd_per_million", None)
                model.pop("output_usd_per_million", None)
            if provider_changed:
                # A new provider must never inherit the old provider's endpoint or key.
                model.pop("base_url", None)
                model.pop("api_key_env", None)
                model.pop("reasoning_effort", None)
            if endpoint_changed:
                model.pop("api_key_env", None)
            model.update(overrides)
    return Policy.model_validate(values)

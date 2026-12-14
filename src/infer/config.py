"""Configuration for the Infer inference engine.

This module defines the validated configuration surface for the engine's core
components, mirroring the architecture outlined in the project README:

* Model loading        -> :class:`ModelConfig`
* Inference execution -> :class:`SamplingConfig`
* KV-cache management -> :class:`CacheConfig`
* Scheduler behaviour -> :class:`SchedulerConfig`
* Serving / API        -> :class:`ServingConfig`
* Single entry point   -> :class:`Config`

Every class is a frozen dataclass with sensible defaults, eager validation in
``__post_init__``, and JSON-friendly ``to_dict`` / ``from_dict`` conversions
suited to CLI parsing and configuration files.

The module is dependency-free (standard library only) and never inspects the
host machine, so it stays independent of the scheduler, cache manager, model
loader, and API server while remaining trivially usable from all of them.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from enum import Enum
from typing import Any

__all__ = [
    "DType",
    "DEFAULT_MODEL",
    "ModelConfig",
    "CacheConfig",
    "SchedulerConfig",
    "SamplingConfig",
    "ServingConfig",
    "Config",
]

#: Default model used by ``infer serve`` (see the project README).
DEFAULT_MODEL = "Qwen/Qwen3-0.6B"


class DType(str, Enum):
    """Supported model parameter dtypes."""

    FLOAT16 = "float16"
    BFLOAT16 = "bfloat16"
    FLOAT32 = "float32"
    INT8 = "int8"
    INT4 = "int4"
    FP8 = "fp8"


def _is_int(value: object) -> bool:
    """True if *value* is an ``int`` (excluding ``bool``)."""
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: object) -> bool:
    """True if *value* is an ``int`` or ``float`` (excluding ``bool``)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _valid_dtype_names() -> str:
    return ", ".join(dtype.value for dtype in DType)


class _BaseConfig:
    """Shared serialization helpers for the configuration dataclasses."""

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Any:
        """Build a configuration from a mapping, rejecting unknown keys."""
        if not isinstance(data, Mapping):
            raise TypeError(
                f"{cls.__name__}.from_dict expects a mapping, "
                f"got {type(data).__name__}."
            )
        unknown = sorted(set(data) - {fld.name for fld in fields(cls)})
        if unknown:
            raise ValueError(
                f"{cls.__name__} does not accept unknown key(s): "
                f"{', '.join(unknown)}."
            )
        return cls(**data)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly mapping of this configuration."""
        result: dict[str, Any] = {}
        for fld in fields(self):
            value = getattr(self, fld.name)
            if isinstance(value, Enum):
                value = value.value
            result[fld.name] = value
        return result


@dataclass(frozen=True)
class ModelConfig(_BaseConfig):
    """Configuration for model loading.

    Attributes:
        model: A Hugging Face model identifier or a local model directory.
        dtype: Parameter dtype used when loading the model.
        device: Device to load the model on (e.g. ``"cuda"``, ``"cpu"``).
        max_model_len: Maximum sequence length (prompt + generated tokens).
        tokenizer: Tokenizer to use; defaults to ``model`` when ``None``.
        revision: Optional Git revision of the remote model to load.
        trust_remote_code: Allow loading a model that relies on custom code.
        cache_dir: Directory used to cache downloaded model files.
    """

    model: str = DEFAULT_MODEL
    dtype: DType | str = DType.FLOAT16
    device: str = "cuda"
    max_model_len: int = 4096
    tokenizer: str | None = None
    revision: str | None = None
    trust_remote_code: bool = False
    cache_dir: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError(
                "ModelConfig.model must be a non-empty model name or path."
            )
        dtype = self.dtype
        if isinstance(dtype, str):
            try:
                dtype = DType(dtype)
            except ValueError:
                raise ValueError(
                    f"ModelConfig.dtype must be one of ({_valid_dtype_names()}), "
                    f"got {dtype!r}."
                )
        elif not isinstance(dtype, DType):
            raise TypeError(
                f"ModelConfig.dtype must be a DType or a string, "
                f"got {type(dtype).__name__}."
            )
        object.__setattr__(self, "dtype", dtype)
        if not isinstance(self.device, str) or not self.device.strip():
            raise ValueError(
                f"ModelConfig.device must be a non-empty string, "
                f"got {self.device!r}."
            )
        for name in ("tokenizer", "revision", "cache_dir"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, str):
                raise TypeError(
                    f"ModelConfig.{name} must be a string or None, "
                    f"got {type(value).__name__}."
                )
        if not _is_int(self.max_model_len) or self.max_model_len < 1:
            raise ValueError(
                f"ModelConfig.max_model_len must be a positive integer, "
                f"got {self.max_model_len!r}."
            )
        if not isinstance(self.trust_remote_code, bool):
            raise TypeError(
                f"ModelConfig.trust_remote_code must be a bool, "
                f"got {type(self.trust_remote_code).__name__}."
            )


@dataclass(frozen=True)
class CacheConfig(_BaseConfig):
    """Configuration for the paged KV cache.

    Attributes:
        block_size: Number of tokens per KV-cache block. Must be a power of two.
        num_blocks: Explicit number of blocks to allocate; when ``None`` the
            number of blocks is derived from ``gpu_memory_fraction``.
        gpu_memory_fraction: Fraction of available GPU memory usable by the
            KV cache, in ``(0.0, 1.0]``.
        enable_prefix_caching: Whether cached computations for shared prompt
            prefixes may be reused across requests.
    """

    block_size: int = 16
    num_blocks: int | None = None
    gpu_memory_fraction: float = 0.85
    enable_prefix_caching: bool = False

    def __post_init__(self) -> None:
        if not _is_int(self.block_size) or self.block_size < 1:
            raise ValueError(
                f"CacheConfig.block_size must be a positive integer, "
                f"got {self.block_size!r}."
            )
        if self.block_size & (self.block_size - 1):
            raise ValueError(
                f"CacheConfig.block_size must be a power of two, "
                f"got {self.block_size}."
            )
        if self.num_blocks is not None and (
            not _is_int(self.num_blocks) or self.num_blocks < 1
        ):
            raise ValueError(
                f"CacheConfig.num_blocks must be a positive integer or None, "
                f"got {self.num_blocks!r}."
            )
        if not _is_number(self.gpu_memory_fraction) or not (
            0.0 < self.gpu_memory_fraction <= 1.0
        ):
            raise ValueError(
                f"CacheConfig.gpu_memory_fraction must be in (0.0, 1.0], "
                f"got {self.gpu_memory_fraction!r}."
            )
        if not isinstance(self.enable_prefix_caching, bool):
            raise TypeError(
                f"CacheConfig.enable_prefix_caching must be a bool, "
                f"got {type(self.enable_prefix_caching).__name__}."
            )


@dataclass(frozen=True)
class SchedulerConfig(_BaseConfig):
    """Configuration for continuous-batching scheduling.

    Attributes:
        max_num_seqs: Maximum number of sequences processed in one batch.
        max_num_batched_tokens: Maximum number of prompt tokens consumed by
            prefill in a single scheduling step.
        continuous_batching: Whether the scheduler may run requests at
            different stages (prefill / decode) in the same step.
    """

    max_num_seqs: int = 256
    max_num_batched_tokens: int = 8192
    continuous_batching: bool = True

    def __post_init__(self) -> None:
        for name in ("max_num_seqs", "max_num_batched_tokens"):
            value = getattr(self, name)
            if not _is_int(value) or value < 1:
                raise ValueError(
                    f"SchedulerConfig.{name} must be a positive integer, "
                    f"got {value!r}."
                )
        if not isinstance(self.continuous_batching, bool):
            raise TypeError(
                f"SchedulerConfig.continuous_batching must be a bool, "
                f"got {type(self.continuous_batching).__name__}."
            )


@dataclass(frozen=True)
class SamplingConfig(_BaseConfig):
    """Configuration for token sampling during generation.

    Attributes:
        max_tokens: Maximum number of tokens a request may generate.
        temperature: Sampling temperature; ``0.0`` selects greedy decoding.
        top_p: Nucleus sampling probability mass in ``(0.0, 1.0]``.
        top_k: Keep only the ``top_k`` most likely tokens; ``-1`` disables it.
        repetition_penalty: Multiplicative penalty for previously generated
            tokens; must be greater than zero.
        frequency_penalty: Per-token penalty proportional to token frequency.
        presence_penalty: Flat penalty for any token that has been generated.
        seed: Optional seed for reproducible sampling.
        stop: Sequences of tokens at which generation stops.
    """

    max_tokens: int = 1024
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = -1
    repetition_penalty: float = 1.0
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    seed: int | None = None
    stop: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not _is_int(self.max_tokens) or self.max_tokens < 1:
            raise ValueError(
                f"SamplingConfig.max_tokens must be a positive integer, "
                f"got {self.max_tokens!r}."
            )
        if not _is_number(self.temperature) or self.temperature < 0.0:
            raise ValueError(
                f"SamplingConfig.temperature must be a non-negative number, "
                f"got {self.temperature!r}."
            )
        if not _is_number(self.top_p) or not (0.0 < self.top_p <= 1.0):
            raise ValueError(
                f"SamplingConfig.top_p must be in (0.0, 1.0], "
                f"got {self.top_p!r}."
            )
        if self.top_k != -1 and (not _is_int(self.top_k) or self.top_k < 1):
            raise ValueError(
                f"SamplingConfig.top_k must be a positive integer or -1, "
                f"got {self.top_k!r}."
            )
        if not _is_number(self.repetition_penalty) or self.repetition_penalty <= 0.0:
            raise ValueError(
                f"SamplingConfig.repetition_penalty must be greater than zero, "
                f"got {self.repetition_penalty!r}."
            )
        for name in ("frequency_penalty", "presence_penalty"):
            value = getattr(self, name)
            if not _is_number(value) or value < 0.0:
                raise ValueError(
                    f"SamplingConfig.{name} must be a non-negative number, "
                    f"got {value!r}."
                )
        if self.seed is not None and not _is_int(self.seed):
            raise TypeError(
                f"SamplingConfig.seed must be an integer or None, "
                f"got {type(self.seed).__name__}."
            )
        if not isinstance(self.stop, (list, tuple)):
            raise TypeError(
                f"SamplingConfig.stop must be a sequence of strings, "
                f"got {type(self.stop).__name__}."
            )
        if any(not isinstance(token, str) or not token for token in self.stop):
            raise ValueError(
                "SamplingConfig.stop must contain only non-empty strings."
            )
        object.__setattr__(self, "stop", tuple(self.stop))


@dataclass(frozen=True)
class ServingConfig(_BaseConfig):
    """Configuration for the OpenAI-compatible HTTP API.

    Attributes:
        host: Interface the server binds to.
        port: Port the server listens on, in ``[0, 65535]``.
        api_key: Optional API key required for authenticated requests.
        enable_streaming: Whether responses may stream tokens as they are
            produced.
        max_concurrent_requests: Maximum requests accepted before the server
            starts rejecting excess load.
    """

    host: str = "0.0.0.0"
    port: int = 8000
    api_key: str | None = None
    enable_streaming: bool = True
    max_concurrent_requests: int = 512

    def __post_init__(self) -> None:
        if not isinstance(self.host, str) or not self.host.strip():
            raise ValueError(
                f"ServingConfig.host must be a non-empty string, "
                f"got {self.host!r}."
            )
        if not _is_int(self.port) or not (0 <= self.port <= 65535):
            raise ValueError(
                f"ServingConfig.port must be in [0, 65535], "
                f"got {self.port!r}."
            )
        if self.api_key is not None and not isinstance(self.api_key, str):
            raise TypeError(
                f"ServingConfig.api_key must be a string or None, "
                f"got {type(self.api_key).__name__}."
            )
        if not isinstance(self.enable_streaming, bool):
            raise TypeError(
                f"ServingConfig.enable_streaming must be a bool, "
                f"got {type(self.enable_streaming).__name__}."
            )
        if (
            not _is_int(self.max_concurrent_requests)
            or self.max_concurrent_requests < 1
        ):
            raise ValueError(
                f"ServingConfig.max_concurrent_requests must be a positive "
                f"integer, got {self.max_concurrent_requests!r}."
            )


@dataclass(frozen=True)
class Config(_BaseConfig):
    """Aggregated engine configuration.

    A single entry point that composes the per-component configurations and
    accepts either pre-built instances or plain mappings for each subsection::

        Config()                                  # all defaults
        Config(model={"dtype": "bfloat16"})
        Config.from_dict({"cache": {"block_size": 32}})

    See the individual configuration classes for the full set of options.
    """

    model: ModelConfig | Mapping[str, Any] = field(default_factory=ModelConfig)
    cache: CacheConfig | Mapping[str, Any] = field(default_factory=CacheConfig)
    scheduler: SchedulerConfig | Mapping[str, Any] = field(
        default_factory=SchedulerConfig
    )
    sampling: SamplingConfig | Mapping[str, Any] = field(
        default_factory=SamplingConfig
    )
    serving: ServingConfig | Mapping[str, Any] = field(default_factory=ServingConfig)

    def __post_init__(self) -> None:
        _coerce(self, "model", "model", ModelConfig)
        _coerce(self, "cache", "cache", CacheConfig)
        _coerce(self, "scheduler", "scheduler", SchedulerConfig)
        _coerce(self, "sampling", "sampling", SamplingConfig)
        _coerce(self, "serving", "serving", ServingConfig)

    def to_dict(self) -> dict[str, Any]:
        """Return nested, JSON-friendly mappings for every subsection."""
        return {
            "model": self.model.to_dict(),
            "cache": self.cache.to_dict(),
            "scheduler": self.scheduler.to_dict(),
            "sampling": self.sampling.to_dict(),
            "serving": self.serving.to_dict(),
        }


def _coerce(config: Any, attribute: str, label: str, cls: type) -> None:
    """Replace a :class:`Config` section with a typed instance when a mapping."""
    value = getattr(config, attribute)
    if isinstance(value, Mapping):
        object.__setattr__(config, attribute, cls.from_dict(value))
    elif not isinstance(value, cls):
        raise TypeError(
            f"Config.{label} must be a {cls.__name__} or a mapping, "
            f"got {type(value).__name__}."
        )

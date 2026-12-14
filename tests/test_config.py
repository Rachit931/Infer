"""Unit tests for :mod:`infer.config`."""

import pytest

from infer.config import (
    DEFAULT_MODEL,
    CacheConfig,
    Config,
    DType,
    ModelConfig,
    SchedulerConfig,
    SamplingConfig,
    ServingConfig,
)


# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------


def test_default_model_config():
    cfg = ModelConfig()
    assert cfg.model == DEFAULT_MODEL
    assert cfg.dtype == DType.FLOAT16
    assert cfg.device == "cuda"
    assert cfg.max_model_len == 4096
    assert cfg.tokenizer is None
    assert cfg.revision is None
    assert cfg.trust_remote_code is False
    assert cfg.cache_dir is None


def test_default_cache_config():
    cfg = CacheConfig()
    assert cfg.block_size == 16
    assert cfg.num_blocks is None
    assert cfg.gpu_memory_fraction == 0.85
    assert cfg.enable_prefix_caching is False


def test_default_scheduler_config():
    cfg = SchedulerConfig()
    assert cfg.max_num_seqs == 256
    assert cfg.max_num_batched_tokens == 8192
    assert cfg.continuous_batching is True


def test_default_sampling_config():
    cfg = SamplingConfig()
    assert cfg.max_tokens == 1024
    assert cfg.temperature == 1.0
    assert cfg.top_p == 1.0
    assert cfg.top_k == -1
    assert cfg.repetition_penalty == 1.0
    assert cfg.frequency_penalty == 0.0
    assert cfg.presence_penalty == 0.0
    assert cfg.seed is None
    assert cfg.stop == ()


def test_default_serving_config():
    cfg = ServingConfig()
    assert cfg.host == "0.0.0.0"
    assert cfg.port == 8000
    assert cfg.api_key is None
    assert cfg.enable_streaming is True
    assert cfg.max_concurrent_requests == 512


def test_default_config():
    cfg = Config()
    assert isinstance(cfg.model, ModelConfig)
    assert isinstance(cfg.cache, CacheConfig)
    assert isinstance(cfg.scheduler, SchedulerConfig)
    assert isinstance(cfg.sampling, SamplingConfig)
    assert isinstance(cfg.serving, ServingConfig)
    assert cfg.model.dtype == DType.FLOAT16
    assert cfg.cache.block_size == 16
    assert cfg.serving.port == 8000


def test_config_is_frozen():
    cfg = Config()
    with pytest.raises(AttributeError):
        cfg.sampling.temperature = 0.5


# ---------------------------------------------------------------------------
# Custom configurations
# ---------------------------------------------------------------------------


def test_custom_model_config_with_string_dtype():
    cfg = ModelConfig(model="org/my-model", dtype="bfloat16", device="cpu")
    assert cfg.model == "org/my-model"
    assert cfg.dtype == DType.BFLOAT16


def test_custom_model_config_with_enum_dtype():
    cfg = ModelConfig(dtype=DType.INT8)
    assert cfg.dtype == DType.INT8


def test_config_accepts_nested_mappings():
    cfg = Config(
        model={"model": "gpt-test", "dtype": "int4"},
        cache={"block_size": 32, "num_blocks": 100},
        scheduler={"max_num_seqs": 4},
        sampling={"max_tokens": 64, "temperature": 0.0},
        serving={"port": 9000, "api_key": "secret"},
    )
    assert cfg.model.dtype == DType.INT4
    assert cfg.cache.block_size == 32
    assert cfg.scheduler.max_num_seqs == 4
    assert cfg.sampling.temperature == 0.0
    assert cfg.serving.port == 9000


def test_config_accepts_instances_and_mappings_mixed():
    model = ModelConfig(model="a/b", dtype="float32")
    sampler = SamplingConfig(stop=["<|end|>"])
    cfg = Config(model=model, sampling=sampler)
    assert cfg.model is model
    assert cfg.sampling is sampler
    assert cfg.cache == CacheConfig()


def test_config_from_dict_partial():
    cfg = Config.from_dict({"sampling": {"top_k": 5}})
    assert cfg.sampling.top_k == 5
    assert cfg.model == ModelConfig()


def test_to_dict_round_trip():
    cfg = Config(
        model={"model": "round/trip", "dtype": "fp8"},
        cache={"block_size": 64},
        serving={"port": 8080},
    )
    data = cfg.to_dict()
    assert data["model"]["dtype"] == "fp8"
    assert isinstance(data["model"]["dtype"], str)
    assert Config.from_dict(data) == cfg


def test_stop_list_is_normalised_to_tuple():
    cfg = SamplingConfig.from_dict({"stop": ["<|end|>", "<|im_end|>"]})
    assert cfg.stop == ("<|end|>", "<|im_end|>")


# ---------------------------------------------------------------------------
# Invalid values
# ---------------------------------------------------------------------------


def test_empty_model_name_rejected():
    with pytest.raises(ValueError, match="model"):
        ModelConfig(model="")


def test_blank_model_name_rejected():
    with pytest.raises(ValueError, match="model"):
        ModelConfig(model="   ")


def test_invalid_dtype_rejected():
    with pytest.raises(ValueError, match="dtype"):
        ModelConfig(dtype="float64")


def test_non_dtype_type_rejected():
    with pytest.raises((TypeError, ValueError)):
        ModelConfig(dtype=3)
    with pytest.raises(TypeError):
        ModelConfig(dtype=object())


def test_max_model_len_rejected():
    with pytest.raises(ValueError, match="max_model_len"):
        ModelConfig(max_model_len=0)
    with pytest.raises(ValueError, match="max_model_len"):
        ModelConfig(max_model_len=-5)
    with pytest.raises(ValueError, match="max_model_len"):
        ModelConfig(max_model_len=True)


def test_device_rejected():
    with pytest.raises(ValueError):
        ModelConfig(device="")


def test_block_size_rejected():
    with pytest.raises(ValueError, match="block_size"):
        CacheConfig(block_size=0)
    with pytest.raises(ValueError, match="block_size"):
        CacheConfig(block_size=-8)
    with pytest.raises(ValueError, match="power of two"):
        CacheConfig(block_size=12)


def test_num_blocks_rejected():
    with pytest.raises(ValueError, match="num_blocks"):
        CacheConfig(num_blocks=0)
    with pytest.raises(ValueError, match="num_blocks"):
        CacheConfig(num_blocks=-1)


def test_gpu_memory_fraction_rejected():
    with pytest.raises(ValueError, match="gpu_memory_fraction"):
        CacheConfig(gpu_memory_fraction=0.0)
    with pytest.raises(ValueError, match="gpu_memory_fraction"):
        CacheConfig(gpu_memory_fraction=1.5)
    with pytest.raises(ValueError, match="gpu_memory_fraction"):
        CacheConfig(gpu_memory_fraction=-0.1)


def test_scheduler_values_rejected():
    with pytest.raises(ValueError, match="max_num_seqs"):
        SchedulerConfig(max_num_seqs=0)
    with pytest.raises(ValueError, match="max_num_batched_tokens"):
        SchedulerConfig(max_num_batched_tokens=0)


def test_sampling_values_rejected():
    with pytest.raises(ValueError, match="temperature"):
        SamplingConfig(temperature=-0.1)
    with pytest.raises(ValueError, match="top_p"):
        SamplingConfig(top_p=0.0)
    with pytest.raises(ValueError, match="top_p"):
        SamplingConfig(top_p=1.5)
    with pytest.raises(ValueError, match="top_k"):
        SamplingConfig(top_k=0)
    with pytest.raises(ValueError, match="repetition_penalty"):
        SamplingConfig(repetition_penalty=0.0)
    with pytest.raises(ValueError, match="frequency_penalty"):
        SamplingConfig(frequency_penalty=-1.0)
    with pytest.raises(ValueError, match="max_tokens"):
        SamplingConfig(max_tokens=0)
    with pytest.raises(ValueError, match="stop"):
        SamplingConfig(stop=("<|end|>", ""))


def test_seed_type_rejected():
    with pytest.raises(TypeError, match="seed"):
        SamplingConfig(seed="42")


def test_stop_type_rejected():
    with pytest.raises(TypeError, match="stop"):
        SamplingConfig(stop="<|end|>")
    with pytest.raises(ValueError, match="stop"):
        SamplingConfig(stop=(1, 2))


def test_port_rejected():
    with pytest.raises(ValueError, match="port"):
        ServingConfig(port=-1)
    with pytest.raises(ValueError, match="port"):
        ServingConfig(port=65536)
    with pytest.raises(ValueError, match="port"):
        ServingConfig(port=8000.5)
    with pytest.raises(ValueError, match="port"):
        ServingConfig(port=True)


def test_host_rejected():
    with pytest.raises(ValueError, match="host"):
        ServingConfig(host="   ")
    with pytest.raises(ValueError, match="host"):
        ServingConfig(host=1234)


def test_max_concurrent_requests_rejected():
    with pytest.raises(ValueError, match="max_concurrent_requests"):
        ServingConfig(max_concurrent_requests=0)


def test_config_rejects_unknown_keys():
    with pytest.raises(ValueError, match="unknown"):
        ModelConfig.from_dict({"model": "a/b", "unknown_key": 1})
    with pytest.raises(ValueError, match="unknown"):
        Config.from_dict({"modle": {}})


def test_config_rejects_invalid_nested_mapping():
    with pytest.raises(ValueError, match="gpu_memory_fraction"):
        Config.from_dict({"cache": {"gpu_memory_fraction": 2.0}})


def test_config_rejects_invalid_section_type():
    with pytest.raises(TypeError, match="model"):
        Config(model="a/b")


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


def test_boundary_values_accepted():
    assert CacheConfig(block_size=1).block_size == 1
    assert CacheConfig(gpu_memory_fraction=1.0).gpu_memory_fraction == 1.0
    assert SamplingConfig(top_p=1.0).top_p == 1.0
    assert SamplingConfig(top_k=-1).top_k == -1
    assert ServingConfig(port=0).port == 0
    assert ServingConfig(port=65535).port == 65535


def test_dtype_construction_accepts_value_strings():
    assert DType("float16") == DType.FLOAT16
    assert ModelConfig(dtype="bfloat16").dtype == DType.BFLOAT16


def test_default_config_equality():
    assert Config() == Config()
    assert Config.from_dict(Config().to_dict()) == Config()

# Infer

**A lightweight LLM inference engine for local GPU-accelerated model serving.**

Infer is an inference engine designed to run large language models efficiently on local GPUs.

Install it, choose a model and start your own inference server. Integrate it into your applications using an OpenAI-compatible API.

## Features

- **Paged KV Cache** — Efficient GPU memory management through block-based allocation.
- **Continuous Batching** — Dynamically schedule multiple inference requests.
- **Prefix Caching** — Reuse cached computations for shared prompt prefixes.
- **PagedAttention** — Efficient attention over paged KV cache blocks.
- **Streaming Generation** — Generate and stream tokens as they are produced.
- **GPU Acceleration** — Leverage NVIDIA GPUs for model inference.
- **OpenAI-Compatible API** — Connect existing applications and AI agents.
- **Local Model Serving** — Run models directly on your own machine.

## Getting Started

### Installation

Install Infer using pip:

```bash
pip install infer
```

*PyPI distribution is planned. Installation will be available once the first release is published.*

Install a compatible PyTorch build for your system using the [official installation guide](https://pytorch.org/get-started/locally/).

### Start the Inference Server

```bash
infer serve --model Qwen/Qwen3-0.6B --port 8000
```

Infer will download the selected model from Hugging Face Hub on its first run and cache it locally for future use.

The inference server will be available at:

```text
http://localhost:8000
```

### Generate Text

Use the OpenAI Python SDK to interact with your locally served model:

```bash
pip install openai
```

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="unused"
)

response = client.chat.completions.create(
    model="Qwen/Qwen3-0.6B",
    messages=[
        {"role": "user", "content": "Explain how KV caching works."}
    ]
)

print(response.choices[0].message.content)
```

## Architecture

```text
       Client Applications
                |
                v
       OpenAI-Compatible API
                |
                v
          Inference Engine
                |
       +--------+--------+
       |        |        |
       v        v        v
   Scheduler  KV Cache  Attention
       |        |        |
       +--------+--------+
                |
                v
           Model Runner
                |
                v
             GPU
```

## Performance Metrics

Infer aims to optimize and measure:

- **Time to First Token (TTFT)**
- **Inter-Token Latency (ITL)**
- **Tokens per Second**
- **Request Throughput**
- **KV Cache Utilization**
- **GPU Memory Usage**

## Roadmap

- [ ] Model loading and autoregressive generation
- [ ] GPU execution using PyTorch
- [ ] KV cache management
- [ ] Paged KV cache and block allocation
- [ ] Prefix caching
- [ ] Continuous batching and scheduling
- [ ] PagedAttention
- [ ] Flash Attention
- [ ] CUDA Graphs
- [ ] Streaming generation
- [ ] OpenAI-compatible HTTP API
- [ ] CLI and PyPI distribution
- [ ] Benchmarking and performance profiling
- [ ] MicroServe addition

## Project Goals

Build a modular, efficient and transparent LLM inference engine while exploring the systems engineering behind modern LLM serving.

## License

MIT License

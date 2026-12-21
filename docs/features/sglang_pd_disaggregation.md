---
sidebar_position: 5
---

# SGLang backend and Prefill-Decode disaggregation

This guide describes the first-class SGLang backend in ServerlessLLM and the
Prefill-Decode (PD) disaggregation control plane that TokenScale will build on.

## What landed

- Backend name: `sglang` (alongside `vllm`, `transformers`, and `dummy`).
- Target runtime: **SGLang 1.0.1** (`pip install sglang==1.0.1`).
- Fast checkpoint loading through `sllm-store` using SGLang's plugin / load-format
  extension points (`load_format="serverless_llm"`).
- Optional PD mode that deploys separate prefill and decode instance pools and
  coordinates SGLang bootstrap metadata (`bootstrap_host`, `bootstrap_port`,
  `bootstrap_room`).
- Role, routing, autoscaling, and per-stage metrics hooks for the next
  TokenScale phase (Token Velocity + convertible decoders).

Existing `vllm`, `transformers`, and `dummy` backends keep their current
behavior. PD is opt-in per model.

## Runtime assumptions

SGLang 1.0.1 on NVIDIA GPUs expects:

- Python `>=3.11`
- CUDA 13 driver / toolkit for the PyPI package (or the official
  `lmsysorg/sglang:v1.0.1` image)
- One GPU per ServerlessLLM instance unless `tp_size` / `tensor_parallel_size`
  is set

PD KV transfer backends supported by SGLang 1.0:

| Backend | When to use |
| --- | --- |
| `mooncake` | Default; RDMA / GPU-direct clusters |
| `mooncake_tcp` | Single node or clusters without RDMA |
| `nixl` | NIXL / UCX deployments |
| `fake` | Functional tests without a transfer engine |
| `mori` / `ascend` | Platform-specific |

This CPU-only development environment cannot launch a real SGLang engine.
Unit tests mock `sglang.Engine` and the store loader. GPU verification is
required before production rollout.

## Install

```bash
pip install -e .
pip install -r requirements-sglang.txt
# or: pip install -e ".[sglang]"
```

Install ServerlessLLM into the same environment as SGLang so the
`sglang.srt.plugins` entry point
`sllm_serverless_llm_loader` is visible to both the Engine process and
spawned scheduler workers.

If you set `SGLANG_PLUGINS`, include `sllm_serverless_llm_loader`.

## Checkpoint loading

vLLM still uses the historical source patch. SGLang 1.0 exposes cleaner hooks:

1. `add_load_format_choices(["serverless_llm"])`
2. Plugin hooks on `LoadConfig._verify_load_format` and `get_model_loader`
3. `ServerlessLLMModelLoader`, which constructs the SGLang module and fills
   parameters from `sllm_store.torch.load_dict`

On register, `StoreManager` downloads the HuggingFace checkpoint to a worker,
loads it with SGLang's default loader (so parameter names match the serving
runtime), and writes per-rank shards under
`$STORAGE_PATH/sglang/<model>/rank_<n>`.

Conversion requires a GPU worker with SGLang installed.

## Deploy a monolithic SGLang model

```bash
sllm deploy --model facebook/opt-1.3b --backend sglang --num-gpus 1
```

Or with a config file whose `"backend"` is `"sglang"`. The backend starts an
in-process `sglang.Engine` (not the HTTP frontend), matching the vLLM backend
lifecycle: `init_backend`, `generate`, `stop`, `shutdown`.

Default `load_format` is `serverless_llm`. Override `backend_config.load_format`
to `auto` / `safetensors` to load HuggingFace weights directly.

## Deploy PD-disaggregated SGLang

```bash
sllm deploy --config examples/sglang_pd/sglang_pd_config.json
```

Equivalent flags:

```bash
sllm deploy --model facebook/opt-1.3b --backend sglang \
  --enable-pd --pd-transfer-backend mooncake_tcp
```

### Configuration schema

```json
{
  "backend": "sglang",
  "enable_pd": true,
  "pd_config": {
    "enabled": true,
    "transfer_backend": "mooncake_tcp",
    "bootstrap_port_base": 8998,
    "metrics_window_s": 10
  },
  "auto_scaling_config": {
    "policy": "concurrency",
    "target": 2,
    "prefill": {"min_instances": 1, "max_instances": 4, "target": 2},
    "decode": {"min_instances": 1, "max_instances": 4, "target": 2},
    "convertible": {"min_instances": 0, "max_instances": 0}
  },
  "backend_config": {
    "pretrained_model_name_or_path": "facebook/opt-1.3b",
    "tp_size": 1,
    "torch_dtype": "float16"
  }
}
```

When PD is enabled, `SllmController` creates a `PDRouter` instead of
`RoundRobinRouter`. The router:

1. Scales prefill, decode, and convertible pools independently.
2. Starts prefill engines with `disaggregation_mode=prefill` and a unique
   bootstrap port.
3. Starts decode engines with `disaggregation_mode=decode`.
4. For each request, picks one ready prefill and one ready decode instance,
   injects bootstrap metadata, calls both `generate` methods concurrently, and
   returns the decode result.

This mirrors SGLang's mini load balancer / `sgl-router` protocol, but stays
inside ServerlessLLM's Ray control plane.

## Instance roles

`sllm.pd.roles.InstanceRole`:

| Role | SGLang `disaggregation_mode` | Purpose |
| --- | --- | --- |
| `monolithic` | `null` | Standard unified engine |
| `prefill` | `prefill` | Prompt / KV producer |
| `decode` | `decode` | Token generation after KV receive |
| `convertible` | `null` | TokenScale convertible decoder placeholder |

Convertible instances are launched as unified engines so a later TokenScale
router can send them prefill work without inventing a new role. The current
`PDRouter.select_pd_pair` hook leaves convertibles unused until that policy
lands.

## TokenScale integration hooks

These surfaces are stable for the next phase:

| Hook | Location | TokenScale use |
| --- | --- | --- |
| Instance role | `InstanceHandle.role`, `SglangBackend.get_status()` | Prefill / decode / convertible accounting |
| Dual-pool scaler | `sllm.pd.autoscaler.pd_auto_scaler` | Replace with Token Velocity formulas |
| Pair selection | `PDRouter.select_pd_pair` | Algorithm 1 (TTFT SLO, then convertible) |
| Stage metrics | `PDRouter.get_pd_metrics()` / `get_autoscaling_metrics()` | `λ`, `V_P`, `V_D`, KV timings |
| Per-request metrics | response `sllm_metrics` | input/output tokens, prefill/decode timestamps |
| Convertible pool | `auto_scaling_config.convertible` | Convertible decoder quota |

`policy: "token_velocity"` currently sizes pools from observed token rates
with the same min/max clamps. It is a metrics-consuming stub, not the full
TokenScale controller.

## GPU verification checklist

On a GPU node with SGLang 1.0.1 and `sllm-store`:

1. Convert a small model (`facebook/opt-125m`) through `sllm deploy --backend sglang`.
2. Confirm the worker logs show the ServerlessLLM loader plugin.
3. Send `/v1/chat/completions` and check `usage.prompt_tokens`.
4. Redeploy with `--enable-pd --pd-transfer-backend mooncake_tcp` (or `fake`
   if the transfer engine is unavailable).
5. Confirm one prefill and one decode instance start, and that completions
   return.
6. Compare load latency against `load_format=auto`.

## Known limitations

- Real SGLang Engine, CUDA graphs, and PD transfer were not executed on the
  CPU-only CI VM.
- Checkpoint conversion currently saves the TP=1 SGLang state dict into each
  requested `rank_*` directory. Multi-GPU tensor parallel serving still needs
  a GPU save path that shards weights per rank.
- Embeddings (`encode`) are not implemented for SGLang.
- Live migration (`resume_kv_cache`) is not a PD KV transfer path.
- `sgl-router` is not launched; ServerlessLLM's `PDRouter` owns request
  fan-out.
- Convertible decoder role switching is represented but not actuated.

# Token Velocity capacity profiles

TokenScale sizes prefill and decode pools from **Token Velocity**: how many
tokens one GPU can finish per second. Those numbers depend on the model,
GPU, tensor-parallel size, and serving engine. They must be measured.

## Format

```json
{
    "placeholder": false,
    "model": "your-model-id",
    "hardware": "your-gpu",
    "notes": "how the numbers were measured",
    "input_buckets": [256, 1024, 8192],
    "output_buckets": [16, 128, 256, 384, 512],
    "capacity_map": {
        "input256_output128": 0.0
    },
    "prefill": 0.0,
    "convertible_prefill": 0.0
}
```

- `capacity_map` keys are `input{I}_output{O}`. The value is decode Token
  Velocity for requests whose input length falls in bucket `I` and whose
  output length falls in bucket `O`.
- `prefill` is prefill Token Velocity: input tokens per second on one
  prefill GPU.
- `convertible_prefill` is the prefill Token Velocity of one convertible
  decoder while it temporarily runs prefill.

Official TokenScale profiles for Llama-3.1-8B and Qwen-2.5-32B live in
[hyscale-lab/TokenScale](https://github.com/hyscale-lab/TokenScale). Those
numbers belong to the paper's models and hardware. Do not copy them onto a
different model or GPU.

`placeholder_unmeasured.json` is a labeled dummy profile for wiring and
CPU tests. Replica counts from that file are not meaningful.

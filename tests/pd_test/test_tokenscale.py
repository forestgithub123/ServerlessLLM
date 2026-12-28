# ---------------------------------------------------------------------------- #
#  ServerlessLLM                                                               #
#  Copyright (c) ServerlessLLM Team 2024                                       #
#                                                                              #
#  Licensed under the Apache License, Version 2.0 (the "License");             #
#  you may not use this file except in compliance with the License.            #
#                                                                              #
#  You may obtain a copy of the License at                                     #
#                                                                              #
#                  http://www.apache.org/licenses/LICENSE-2.0                  #
#                                                                              #
#  Unless required by applicable law or agreed to in writing, software         #
#  distributed under the License is distributed on an "AS IS" BASIS,           #
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.    #
#  See the License for the specific language governing permissions and         #
#  limitations under the License.                                              #
# ---------------------------------------------------------------------------- #
import asyncio
from pathlib import Path

import pytest

from sllm.pd.autoscaler import (
    StabilizationWindow,
    apply_scale_guards,
    decode_instances_needed,
    pd_auto_scaler,
    prefill_instances_needed,
)
from sllm.pd.burst import (
    check_prefill_capacity_exceed,
    decide_convertible_route,
)
from sllm.pd.capacity import (
    load_capacity_profile,
    locate_bucket,
    parse_capacity_profile,
    predict_request_type,
    request_output_length,
)
from sllm.pd.metrics import ArrivalTokenMeter
from sllm.routers.pd_router import PDRouter
from sllm.utils import InstanceHandle

PROFILE = {
    "placeholder": True,
    "input_buckets": [256, 1024, 8192],
    "output_buckets": [16, 128, 256],
    "capacity_map": {
        "input256_output16": 100.0,
        "input256_output128": 50.0,
        "input256_output256": 25.0,
        "input1024_output16": 100.0,
        "input1024_output128": 50.0,
        "input1024_output256": 25.0,
        "input8192_output16": 100.0,
        "input8192_output128": 50.0,
        "input8192_output256": 25.0,
    },
    "prefill": 100.0,
    "convertible_prefill": 80.0,
}


def test_locate_bucket_matches_official_ceilings():
    buckets = [256, 1024, 8192]
    assert locate_bucket(1, buckets) == 256
    assert locate_bucket(256, buckets) == 256
    assert locate_bucket(257, buckets) == 1024
    assert locate_bucket(1024, buckets) == 1024
    assert locate_bucket(9000, buckets) == 8192


def test_predict_request_type_uses_max_tokens_bucket():
    profile = parse_capacity_profile(PROFILE)
    request_type = predict_request_type(profile, 200, 100)
    assert request_type.input_bucket == 256
    assert request_type.output_bucket == 128
    assert request_type.key() == "input256_output128"
    assert request_output_length({"max_tokens": 64}) == 64
    assert request_output_length({"max_new_tokens": 32}) == 32
    assert request_output_length({}) == 16


def test_placeholder_profile_is_labeled():
    path = Path(
        "examples/sglang_pd/capacity_profiles/placeholder_unmeasured.json"
    )
    profile = load_capacity_profile(str(path))
    assert profile.placeholder is True
    assert "PLACEHOLDER" in profile.notes
    assert profile.prefill > 0


def test_prefill_and_decode_token_velocity_counts():
    assert prefill_instances_needed(0, 100) == 0
    assert prefill_instances_needed(100, 100) == 1
    assert prefill_instances_needed(101, 100) == 2
    assert prefill_instances_needed(250, 100) == 3

    profile = parse_capacity_profile(PROFILE)
    needed, raw = decode_instances_needed(
        {"input256_output128": 50.0, "input256_output16": 100.0},
        profile,
    )
    assert raw == pytest.approx(2.0)
    assert needed == 2

    needed, raw = decode_instances_needed(
        {"input256_output128": 80.0},
        profile,
    )
    assert raw == pytest.approx(1.6)
    assert needed == 2


def test_scale_down_window_grace_and_zero_guard():
    window = StabilizationWindow(10)
    first = apply_scale_guards(
        4,
        min_instances=1,
        max_instances=8,
        last_request_time=100.0,
        now=100.0,
        grace_period_s=30,
        window=window,
    )
    assert first == 4
    held = apply_scale_guards(
        1,
        min_instances=1,
        max_instances=8,
        last_request_time=101.0,
        now=105.0,
        grace_period_s=30,
        window=window,
    )
    assert held == 4
    zero = apply_scale_guards(
        0,
        min_instances=0,
        max_instances=8,
        last_request_time=200.0,
        now=210.0,
        grace_period_s=30,
        window=None,
    )
    assert zero == 1
    released = apply_scale_guards(
        0,
        min_instances=0,
        max_instances=8,
        last_request_time=200.0,
        now=240.0,
        grace_period_s=30,
        window=None,
    )
    assert released == 0


def test_burst_detection_matches_official_bounds():
    assert check_prefill_capacity_exceed(14000, 1, 14000, 1, 11000) is False
    assert check_prefill_capacity_exceed(14001, 1, 14000, 1, 11000) is True
    assert check_prefill_capacity_exceed(24999, 1, 14000, 1, 11000) is True
    assert check_prefill_capacity_exceed(25000, 1, 14000, 1, 11000) is False
    assert check_prefill_capacity_exceed(100, 1, 100, 0, 80) is False


def test_convertible_routing_decisions():
    disabled = decide_convertible_route(
        tokenscale_enabled=False,
        prefill_capacity_exceed=True,
        convertible_available=True,
        warmup_ready=True,
    )
    assert disabled.skip_prefill is False

    warmup = decide_convertible_route(
        tokenscale_enabled=True,
        prefill_capacity_exceed=True,
        convertible_available=True,
        warmup_ready=False,
    )
    assert warmup.reason == "convertible_warmup"
    assert warmup.skip_prefill is False

    missing = decide_convertible_route(
        tokenscale_enabled=True,
        prefill_capacity_exceed=True,
        convertible_available=False,
        warmup_ready=True,
    )
    assert missing.skip_prefill is False

    active = decide_convertible_route(
        tokenscale_enabled=True,
        prefill_capacity_exceed=True,
        convertible_available=True,
        warmup_ready=True,
    )
    assert active.use_convertible is True
    assert active.skip_prefill is True


def test_arrival_meter_counts_tokens_before_completion():
    profile = parse_capacity_profile(PROFILE)
    meter = ArrivalTokenMeter(profile=profile, window_s=1.0)
    info = meter.record_arrival(40, 100, now=10.0)
    assert info["current_input_tokens"] == 40
    assert info["bucket_key"] == "input256_output128"
    assert info["bucket_tokens"] == 40 + 128
    meter.record_arrival(10, 16, now=10.2)
    snap = meter.snapshot(now=11.0)
    assert snap["arrival_input_token_rate"] == 50.0
    assert snap["bucket_token_rates"]["input256_output128"] == 168.0
    assert snap["current_window_input_tokens"] == 0


@pytest.mark.asyncio
async def test_token_velocity_scaler_requires_profile_and_sizes_pools():
    metrics = {
        "arrival_input_token_rate": 250.0,
        "bucket_token_rates": {"input256_output128": 80.0},
        "last_request_time": 10.0,
        "now": 10.0,
        "capacity_profile": parse_capacity_profile(PROFILE),
    }
    config = {
        "policy": "token_velocity",
        "convert_instance": 1,
        "scale_down_to_zero_grace_period": 30,
        "prefill": {"min_instances": 1, "max_instances": 8},
        "decode": {"min_instances": 1, "max_instances": 8},
        "convertible": {"min_instances": 1, "max_instances": 1},
        "capacity_profile": PROFILE,
    }
    desired = await pd_auto_scaler(metrics, config)
    assert desired["prefill"] == 3
    assert desired["decode"] == 2
    assert desired["convertible"] == 1


class _FakeRemote:
    def __init__(self, result):
        self.result = result
        self.calls = []

    def remote(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        fut = asyncio.get_running_loop().create_future()
        fut.set_result(self.result)
        return fut


class _FakeBackend:
    def __init__(self, name, role):
        self.name = name
        self.role = role
        self.generate = _FakeRemote(
            {
                "id": "req",
                "choices": [
                    {"message": {"role": "assistant", "content": name}}
                ],
                "usage": {"prompt_tokens": 2, "completion_tokens": 1},
                "sllm_metrics": {"role": role},
            }
        )


def _ready_handle(instance_id, role, backend, max_queue=8):
    handle = InstanceHandle(instance_id, max_queue_length=max_queue, num_gpu=1)
    handle.role = role
    handle.ready = True
    handle.convertible = role == "convertible"
    handle.created_at = 0.0
    handle.backend_instance = backend
    if role == "prefill":
        handle.bootstrap_host = "127.0.0.1"
        handle.bootstrap_port = 8998
    return handle


@pytest.mark.asyncio
async def test_default_pd_path_ignores_convertible_pool():
    router = PDRouter(
        "test-model",
        {"num_cpus": 1, "num_gpus": 1},
        "sglang",
        {"pd_config": {"enabled": True, "transfer_backend": "fake"}},
        {"pd_config": {"enabled": True, "transfer_backend": "fake"}},
    )
    router.running = True
    prefill = _ready_handle("p0", "prefill", _FakeBackend("prefill-out", "p"))
    decode = _ready_handle("d0", "decode", _FakeBackend("decode-out", "d"))
    convertible = _ready_handle(
        "c0", "convertible", _FakeBackend("convert-out", "c")
    )
    router.ready_inference_instances = {
        "p0": prefill,
        "d0": decode,
        "c0": convertible,
    }
    result = await router.inference(
        {"model": "test-model", "prompt": "hello world", "request_id": "req"},
        "generate",
    )
    assert result["choices"][0]["message"]["content"] == "decode-out"
    assert convertible.backend_instance.generate.calls == []
    assert result["sllm_metrics"]["tokenscale"]["path"] == "pd"


@pytest.mark.asyncio
async def test_tokenscale_routes_burst_to_convertible_with_original_request():
    scaling = {
        "policy": "token_velocity",
        "capacity_profile": PROFILE,
        "convert_instance": 1,
        "convert_max_request": 2,
        "convertible_warmup_s": 0,
        "prefill": {"min_instances": 1, "max_instances": 2},
        "decode": {"min_instances": 1, "max_instances": 2},
        "convertible": {"min_instances": 1, "max_instances": 1},
    }
    router = PDRouter(
        "test-model",
        {"num_cpus": 1, "num_gpus": 1},
        "sglang",
        {"pd_config": {"enabled": True, "transfer_backend": "fake"}},
        {
            "pd_config": {"enabled": True, "transfer_backend": "fake"},
            "auto_scaling_config": scaling,
        },
    )
    router.running = True
    router.auto_scaling_config = scaling
    prefill = _ready_handle("p0", "prefill", _FakeBackend("prefill-out", "p"))
    decode = _ready_handle("d0", "decode", _FakeBackend("decode-out", "d"))
    convertible = _ready_handle(
        "c0", "convertible", _FakeBackend("convert-out", "c"), max_queue=2
    )
    router.ready_inference_instances = {
        "p0": prefill,
        "d0": decode,
        "c0": convertible,
    }
    prompt = " ".join(["tok"] * 150)
    result = await router.inference(
        {
            "model": "test-model",
            "prompt": prompt,
            "max_tokens": 32,
            "request_id": "burst-1",
        },
        "generate",
    )
    assert result["choices"][0]["message"]["content"] == "convert-out"
    assert prefill.backend_instance.generate.calls == []
    assert decode.backend_instance.generate.calls == []
    sent = convertible.backend_instance.generate.calls[0][1]["request_data"]
    assert sent["prompt"] == prompt
    assert sent["max_tokens"] == 32
    assert "bootstrap_host" not in sent
    assert sent["pd_stage"] == "convertible"
    assert result["sllm_metrics"]["role_path"] == "convertible"
    assert result["sllm_metrics"]["tokenscale"]["skip_prefill"] is True


@pytest.mark.asyncio
async def test_tokenscale_respects_convertible_concurrency_limit():
    scaling = {
        "policy": "token_velocity",
        "capacity_profile": PROFILE,
        "convert_instance": 1,
        "convert_max_request": 1,
        "convertible_warmup_s": 0,
        "prefill": {"min_instances": 1, "max_instances": 2},
        "decode": {"min_instances": 1, "max_instances": 2},
    }
    router = PDRouter(
        "test-model",
        {"num_cpus": 1, "num_gpus": 1},
        "sglang",
        {},
        {
            "pd_config": {"enabled": True},
            "auto_scaling_config": scaling,
        },
    )
    router.running = True
    prefill = _ready_handle("p0", "prefill", _FakeBackend("prefill-out", "p"))
    decode = _ready_handle("d0", "decode", _FakeBackend("decode-out", "d"))
    convertible = _ready_handle(
        "c0", "convertible", _FakeBackend("convert-out", "c"), max_queue=1
    )
    convertible.concurrency = 1
    router.ready_inference_instances = {
        "p0": prefill,
        "d0": decode,
        "c0": convertible,
    }
    prompt = " ".join(["tok"] * 150)
    result = await router.inference(
        {
            "model": "test-model",
            "prompt": prompt,
            "max_tokens": 8,
            "request_id": "burst-2",
        },
        "generate",
    )
    assert result["choices"][0]["message"]["content"] == "decode-out"
    assert convertible.backend_instance.generate.calls == []

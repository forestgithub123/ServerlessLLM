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

import pytest

from sllm.pd.autoscaler import pd_auto_scaler
from sllm.pd.bootstrap import (
    allocate_bootstrap_port,
    build_bootstrap_metadata,
    generate_bootstrap_room,
)
from sllm.pd.metrics import PdMetricsCollector
from sllm.pd.roles import (
    InstanceRole,
    parse_instance_role,
    sglang_disaggregation_mode,
)
from sllm.routers.pd_router import PDRouter, _estimate_input_tokens
from sllm.utils import InstanceHandle


def test_parse_instance_role_aliases():
    assert parse_instance_role(None) == InstanceRole.MONOLITHIC
    assert parse_instance_role("prefill") == InstanceRole.PREFILL
    assert parse_instance_role("D") == InstanceRole.DECODE
    assert parse_instance_role("convertible") == InstanceRole.CONVERTIBLE
    assert sglang_disaggregation_mode(InstanceRole.PREFILL) == "prefill"
    assert sglang_disaggregation_mode(InstanceRole.CONVERTIBLE) == "null"


def test_bootstrap_helpers():
    room = generate_bootstrap_room()
    assert 0 <= room < 2**63
    used = set()
    port1 = allocate_bootstrap_port(used, 8998)
    port2 = allocate_bootstrap_port(used, 8998)
    assert port1 == 8998
    assert port2 == 8999
    meta = build_bootstrap_metadata("10.0.0.1", 8998, bootstrap_room=7)
    assert meta["bootstrap_host"] == "10.0.0.1"
    assert meta["bootstrap_room"] == 7


def test_metrics_collector_rates():
    collector = PdMetricsCollector(window_s=10.0)
    collector.start_request("r1", arrival_time=100.0, input_tokens=10)
    metrics = collector.finish_request("r1", output_tokens=4, finish_time=101.0)
    assert metrics is not None
    snapshot = collector.snapshot(now=101.0)
    assert snapshot["input_tokens_total"] == 10
    assert snapshot["output_tokens_total"] == 4
    assert snapshot["input_token_rate"] == 1.0
    record = snapshot["recent_requests"][0]
    assert record["e2e_latency_s"] == 1.0


@pytest.mark.asyncio
async def test_pd_auto_scaler_concurrency_and_token_velocity():
    metrics = {
        "request_count": 5,
        "prefill_request_count": 5,
        "decode_request_count": 5,
        "input_token_rate": 100.0,
        "output_token_rate": 40.0,
    }
    config = {
        "policy": "concurrency",
        "target": 2,
        "min_instances": 1,
        "max_instances": 8,
        "prefill": {"min_instances": 1, "max_instances": 8, "target": 2},
        "decode": {"min_instances": 1, "max_instances": 8, "target": 2},
        "convertible": {"min_instances": 0, "max_instances": 2},
    }
    desired = await pd_auto_scaler(metrics, config)
    assert desired["prefill"] == 3
    assert desired["decode"] == 3
    assert desired["convertible"] == 0

    config["policy"] = "token_velocity"
    config["capacity_profile"] = {
        "placeholder": True,
        "input_buckets": [256],
        "output_buckets": [128],
        "capacity_map": {"input256_output128": 20.0},
        "prefill": 50.0,
        "convertible_prefill": 40.0,
    }
    metrics["arrival_input_token_rate"] = 100.0
    metrics["bucket_token_rates"] = {"input256_output128": 40.0}
    metrics["now"] = 1.0
    desired = await pd_auto_scaler(metrics, config)
    assert desired["prefill"] == 2
    assert desired["decode"] == 2
    assert desired["convertible"] == 0


def test_estimate_input_tokens():
    assert _estimate_input_tokens({"input_tokens": [1, 2, 3]}) == 3
    assert _estimate_input_tokens({"prompt": "hello world"}) == 2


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
        self.get_status = _FakeRemote(
            {
                "role": role,
                "bootstrap_host": "127.0.0.1",
                "bootstrap_port": 8998,
            }
        )


@pytest.mark.asyncio
async def test_pd_router_coordinates_prefill_and_decode():
    router = PDRouter(
        "test-model",
        {"num_cpus": 1, "num_gpus": 1},
        "sglang",
        {"pd_config": {"enabled": True, "transfer_backend": "fake"}},
        {"pd_config": {"enabled": True, "transfer_backend": "fake"}},
    )
    router.running = True
    prefill = InstanceHandle("p0", max_queue_length=4, num_gpu=1)
    prefill.role = "prefill"
    prefill.ready = True
    prefill.bootstrap_host = "127.0.0.1"
    prefill.bootstrap_port = 8998
    prefill.backend_instance = _FakeBackend("prefill-out", "prefill")
    decode = InstanceHandle("d0", max_queue_length=4, num_gpu=1)
    decode.role = "decode"
    decode.ready = True
    decode.backend_instance = _FakeBackend("decode-out", "decode")
    router.ready_inference_instances = {"p0": prefill, "d0": decode}

    result = await router.inference(
        {"model": "test-model", "prompt": "hello world", "request_id": "req"},
        "generate",
    )
    assert result["choices"][0]["message"]["content"] == "decode-out"
    prefill_call = prefill.backend_instance.generate.calls[0][1]["request_data"]
    decode_call = decode.backend_instance.generate.calls[0][1]["request_data"]
    assert prefill_call["bootstrap_host"] == "127.0.0.1"
    assert prefill_call["bootstrap_port"] == 8998
    assert prefill_call["bootstrap_room"] == decode_call["bootstrap_room"]
    assert prefill_call["pd_stage"] == "prefill"
    assert decode_call["pd_stage"] == "decode"
    metrics = await router.get_pd_metrics()
    assert metrics["completed_requests"] == 1
    assert "p0" in metrics["pools"]["prefill"]
    assert "d0" in metrics["pools"]["decode"]


@pytest.mark.asyncio
async def test_pd_router_role_backend_config():
    router = PDRouter(
        "test-model",
        {"num_cpus": 1, "num_gpus": 1},
        "sglang",
        {},
        {"pd_config": {"transfer_backend": "nixl"}},
    )
    handle = InstanceHandle("p0", 1, 1)
    handle.bootstrap_port = 9001
    cfg = router._backend_config_for_role(InstanceRole.PREFILL, handle)
    assert cfg["disaggregation_mode"] == "prefill"
    assert cfg["disaggregation_bootstrap_port"] == 9001
    assert cfg["disaggregation_transfer_backend"] == "nixl"
    decode_cfg = router._backend_config_for_role(InstanceRole.DECODE, handle)
    assert decode_cfg["disaggregation_mode"] == "decode"
    conv_cfg = router._backend_config_for_role(InstanceRole.CONVERTIBLE, handle)
    assert conv_cfg["disaggregation_mode"] == "null"
    assert conv_cfg["role"] == "convertible"


def test_inference_instance_registers_sglang():
    from pathlib import Path

    source = Path("sllm/inference_instance.py").read_text()
    assert 'backend == "sglang"' in source
    assert "SglangBackend" in source

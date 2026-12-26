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
import sys
import types
from unittest.mock import patch

import pytest

from sllm.backends.backend_utils import BackendStatus
from sllm.backends.sglang_backend import SglangBackend, process_sglang_output
from sllm.pd.roles import InstanceRole


class FakeEngine:
    last_kwargs = None
    last_generate = None

    def __init__(self, **kwargs):
        FakeEngine.last_kwargs = kwargs
        self.kwargs = kwargs
        self.shutdown_called = False

    async def async_generate(self, **kwargs):
        FakeEngine.last_generate = kwargs
        return {
            "text": "hello world",
            "meta_info": {
                "prompt_tokens": 4,
                "completion_tokens": 2,
                "finish_reason": {"type": "stop"},
            },
        }

    def shutdown(self):
        self.shutdown_called = True


@pytest.fixture
def fake_sglang(monkeypatch):
    module = types.ModuleType("sglang")
    module.Engine = FakeEngine
    monkeypatch.setitem(sys.modules, "sglang", module)
    return module


@pytest.fixture
def backend_config():
    return {
        "pretrained_model_name_or_path": "test-model",
        "load_format": "dummy",
        "torch_dtype": "float16",
        "role": "monolithic",
    }


def test_process_sglang_output():
    result = process_sglang_output(
        {
            "text": "ok",
            "meta_info": {"prompt_tokens": 3, "completion_tokens": 1},
        },
        "m",
        "rid",
    )
    assert result["choices"][0]["message"]["content"] == "ok"
    assert result["usage"]["total_tokens"] == 4
    assert result["sllm_metrics"]["input_tokens"] == 3


def test_init_sets_pd_role_and_bootstrap():
    backend = SglangBackend(
        "test-model",
        {
            "load_format": "dummy",
            "role": "prefill",
            "disaggregation_bootstrap_port": 19001,
            "disaggregation_transfer_backend": "fake",
        },
    )
    assert backend.role == InstanceRole.PREFILL
    assert backend.engine_kwargs["disaggregation_mode"] == "prefill"
    assert backend.engine_kwargs["disaggregation_bootstrap_port"] == 19001
    assert backend.engine_kwargs["disaggregation_transfer_backend"] == "fake"


@pytest.mark.asyncio
async def test_init_generate_shutdown(fake_sglang, backend_config):
    backend = SglangBackend("test-model", backend_config)
    with patch(
        "sllm.backends.sglang_backend.ensure_registered", return_value=None
    ):
        await backend.init_backend()
    assert backend.status == BackendStatus.RUNNING
    assert FakeEngine.last_kwargs["load_format"] == "dummy"

    response = await backend.generate(
        {
            "model": "test-model",
            "prompt": "hello",
            "max_tokens": 8,
            "request_id": "req-1",
        }
    )
    assert response["id"] == "req-1"
    assert response["choices"][0]["message"]["content"] == "hello world"
    assert response["usage"]["prompt_tokens"] == 4
    assert FakeEngine.last_generate["sampling_params"]["max_new_tokens"] == 8

    status = await backend.get_status()
    assert status["role"] == "monolithic"
    metrics = await backend.get_metrics()
    assert metrics["recent"]

    await backend.shutdown()
    assert backend.status == BackendStatus.DELETING


@pytest.mark.asyncio
async def test_generate_without_init(backend_config):
    backend = SglangBackend("test-model", backend_config)
    response = await backend.generate({"prompt": "hello"})
    assert "error" in response


@pytest.mark.asyncio
async def test_pd_generate_forwards_bootstrap(fake_sglang):
    backend = SglangBackend(
        "test-model",
        {
            "load_format": "dummy",
            "role": "decode",
            "disaggregation_transfer_backend": "fake",
        },
    )
    with patch(
        "sllm.backends.sglang_backend.ensure_registered", return_value=None
    ):
        await backend.init_backend()
    await backend.generate(
        {
            "prompt": "hello",
            "bootstrap_host": "10.0.0.8",
            "bootstrap_port": 8998,
            "bootstrap_room": 123,
        }
    )
    assert FakeEngine.last_generate["bootstrap_host"] == "10.0.0.8"
    assert FakeEngine.last_generate["bootstrap_port"] == 8998
    assert FakeEngine.last_generate["bootstrap_room"] == 123
    await backend.stop()
    assert backend.status == BackendStatus.DELETING


@pytest.mark.asyncio
async def test_encode_not_implemented(fake_sglang, backend_config):
    backend = SglangBackend("test-model", backend_config)
    with patch(
        "sllm.backends.sglang_backend.ensure_registered", return_value=None
    ):
        await backend.init_backend()
    result = await backend.encode({"input": ["hi"]})
    assert "error" in result


class _FakeTokenizer:
    def __init__(self, chat_template=None):
        self.chat_template = chat_template
        self.applied = None

    def apply_chat_template(
        self, messages, tokenize=False, add_generation_prompt=True
    ):
        self.applied = {
            "messages": messages,
            "tokenize": tokenize,
            "add_generation_prompt": add_generation_prompt,
        }
        parts = [f"{m['role']}:{m['content']}" for m in messages]
        return "|".join(parts) + "|assistant:"


def _backend_for_prompt(backend_config, tokenizer=None):
    backend = SglangBackend("test-model", backend_config)
    engine = FakeEngine()
    if tokenizer is not None:
        engine.tokenizer_manager = types.SimpleNamespace(tokenizer=tokenizer)
    backend.engine = engine
    return backend


def test_build_prompt_passthrough(backend_config):
    backend = _backend_for_prompt(backend_config)
    request = {
        "prompt": "plain text",
        "messages": [{"role": "user", "content": "x"}],
    }
    assert backend._build_prompt(request) == "plain text"
    assert "prompt" not in request


def test_build_prompt_chat_template(backend_config):
    tokenizer = _FakeTokenizer(chat_template="{{ messages }}")
    backend = _backend_for_prompt(backend_config, tokenizer)
    prompt = backend._build_prompt(
        {
            "messages": [
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "hi"},
            ]
        }
    )
    assert prompt == "user:hello|assistant:hi|assistant:"
    assert tokenizer.applied["tokenize"] is False
    assert tokenizer.applied["add_generation_prompt"] is True


def test_build_prompt_base_model_no_role_prefix(backend_config):
    backend = _backend_for_prompt(backend_config)
    prompt = backend._build_prompt(
        {
            "messages": [
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "world"},
            ]
        }
    )
    assert prompt == "hello\nworld"
    assert "user:" not in prompt
    assert "assistant:" not in prompt

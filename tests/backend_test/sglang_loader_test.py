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
import os
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sllm.backends.sglang_loader import (
    SERVERLESS_LLM_LOAD_FORMAT,
    resolve_store_model_path,
)
from sllm.backends.sglang_plugin import (
    _get_model_loader_around,
    _verify_load_format_around,
    register,
)


def test_resolve_store_model_path_prefers_rank_dir(tmp_path, monkeypatch):
    storage = tmp_path / "models"
    model_dir = storage / "sglang" / "opt"
    rank_dir = model_dir / "rank_0"
    rank_dir.mkdir(parents=True)
    monkeypatch.setenv("STORAGE_PATH", str(storage))
    resolved = resolve_store_model_path(str(model_dir), rank=0)
    assert resolved == os.path.join("sglang", "opt", "rank_0")


def test_verify_load_format_accepts_serverless_llm():
    called = {"original": False}

    def original(self):
        called["original"] = True

    cfg = SimpleNamespace(
        load_format="serverless_llm",
        model_loader_extra_config={},
        ignore_patterns=None,
    )
    _verify_load_format_around(original, cfg)
    assert cfg.load_format == SERVERLESS_LLM_LOAD_FORMAT
    assert called["original"] is False
    assert cfg.ignore_patterns == ["original/**/*"]


def test_verify_load_format_falls_through():
    called = {"original": False}

    def original(self):
        called["original"] = True
        return "ok"

    cfg = SimpleNamespace(load_format="auto")
    assert _verify_load_format_around(original, cfg) == "ok"
    assert called["original"] is True


def test_get_model_loader_hook_selects_sllm_loader():
    sentinel = object()

    def original(load_config, model_config=None):
        return "default"

    load_config = SimpleNamespace(load_format="serverless_llm")
    with patch(
        "sllm.backends.sglang_plugin.ServerlessLLMModelLoader",
        return_value=sentinel,
    ) as mocked:
        result = _get_model_loader_around(original, load_config, None)
    assert result is sentinel
    mocked.assert_called_once_with(load_config)

    other = SimpleNamespace(load_format="auto")
    assert _get_model_loader_around(original, other, None) == "default"


def test_register_is_noop_without_sglang():
    # Importing the plugin must not require SGLang to be installed.
    register()

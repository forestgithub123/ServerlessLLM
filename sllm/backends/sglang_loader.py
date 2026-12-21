# ---------------------------------------------------------------------------- #
#  serverlessllm                                                               #
#  copyright (c) serverlessllm team 2024                                       #
#                                                                              #
#  licensed under the apache license, version 2.0 (the "license");             #
#  you may not use this file except in compliance with the license.            #
#                                                                              #
#  you may obtain a copy of the license at                                     #
#                                                                              #
#                  http://www.apache.org/licenses/license-2.0                  #
#                                                                              #
#  unless required by applicable law or agreed to in writing, software         #
#  distributed under the license is distributed on an "as is" basis,           #
#  without warranties or conditions of any kind, either express or implied.    #
#  see the license for the specific language governing permissions and         #
#  limitations under the license.                                              #
# ---------------------------------------------------------------------------- #
"""SGLang model loader that reads ServerlessLLM checkpoints.

SGLang 1.0 does not ship a first-party ``serverless_llm`` load format. The
supported extension points used here are:

* ``sglang.srt.arg_groups.choices.add_load_format_choices``
* ``LoadConfig._verify_load_format`` (plugin hook)
* ``get_model_loader`` (plugin hook)

The loader itself follows SGLang's ``BaseModelLoader`` contract and writes
weights into GPU tensors through ``sllm_store.torch.load_dict``.
"""

import collections
import gc
import os
from typing import Any, Dict, Optional

from sllm.logger import init_logger

logger = init_logger(__name__)

SERVERLESS_LLM_LOAD_FORMAT = "serverless_llm"


def _filter_subtensors(
    tensors: Dict[str, Any],
) -> Dict[str, Any]:
    """Drop tensors that alias a larger storage region."""
    same_storage_groups = collections.defaultdict(list)
    for key, tensor in tensors.items():
        if getattr(tensor, "numel", lambda: 0)():
            ptr = tensor.untyped_storage().data_ptr()
            same_storage_groups[tensor.device, ptr].append((key, tensor))

    def get_end_ptr(tensor) -> int:
        return tensor.view(-1)[-1].data_ptr() + tensor.element_size()

    result = {}
    for group in same_storage_groups.values():
        for key, tensor in group:
            start, end = tensor.data_ptr(), get_end_ptr(tensor)
            for other_key, other in group:
                if not other.is_contiguous():
                    continue
                other_start, other_end = other.data_ptr(), get_end_ptr(other)
                if start < other_start or other_end < end:
                    continue
                if (
                    other_start < start
                    or end < other_end
                    or not tensor.is_contiguous()
                ):
                    break
                if other_key > key:
                    break
            else:
                result[key] = tensor
    return result


def _remove_prefix(path: str, prefix: str) -> str:
    path = os.path.normpath(path)
    prefix = os.path.normpath(prefix)
    if path.startswith(prefix):
        return path[len(prefix) :].lstrip(os.sep)
    return path


def resolve_store_model_path(
    model_path: str, rank: int = 0, storage_path: Optional[str] = None
) -> str:
    """Return the sllm-store model id for a local SGLang checkpoint dir."""
    storage_path = storage_path or os.getenv(
        "STORAGE_PATH", os.path.expanduser("~/models")
    )
    rank_path = os.path.join(model_path, f"rank_{rank}")
    local_path = rank_path if os.path.isdir(rank_path) else model_path
    return _remove_prefix(local_path, storage_path)


def _import_sglang_loader_base():
    from sglang.srt.model_loader.loader import (  # type: ignore
        BaseModelLoader,
        DefaultModelLoader,
        post_load_weights,
    )

    return BaseModelLoader, DefaultModelLoader, post_load_weights


class ServerlessLLMModelLoader:
    """Load SGLang weights from an sllm-store checkpoint.

    Instantiated by the plugin-wrapped ``get_model_loader``. The class is
    constructed lazily against SGLang's ``BaseModelLoader`` so importing this
    module does not require SGLang or a GPU.
    """

    def __new__(cls, load_config):
        BaseModelLoader, DefaultModelLoader, post_load_weights = (
            _import_sglang_loader_base()
        )

        class _Loader(BaseModelLoader):
            def __init__(self, load_config):
                super().__init__(load_config)
                self._default_loader = DefaultModelLoader(load_config)

            def download_model(self, model_config) -> None:
                return None

            def load_model(self, *, model_config, device_config):
                import torch

                from sllm_store.torch import load_dict

                try:
                    from sglang.srt.distributed import (  # type: ignore
                        get_tensor_model_parallel_rank,
                    )

                    rank = get_tensor_model_parallel_rank()
                except Exception:
                    rank = 0

                model = self._default_loader.construct_model(
                    model_config=model_config, device_config=device_config
                )
                state_dict = _filter_subtensors(model.state_dict())
                key_list = list(state_dict.keys())

                store_path = resolve_store_model_path(
                    model_config.model_path, rank=rank
                )
                device_id = (
                    torch.cuda.current_device()
                    if torch.cuda.is_available()
                    else 0
                )
                logger.info(
                    "Loading ServerlessLLM checkpoint %s onto device %s",
                    store_path,
                    device_id,
                )
                sllm_state_dict = load_dict(store_path, {"": device_id})

                missing = []
                for key, param in model.named_parameters(recurse=True):
                    if key not in key_list:
                        continue
                    tensor = sllm_state_dict.get(key)
                    if tensor is None:
                        missing.append(key)
                        continue
                    param.data = tensor
                    state_dict.pop(key, None)
                if missing:
                    raise ValueError(
                        "Missing keys in ServerlessLLM checkpoint: "
                        f"{tuple(missing)}"
                    )
                if state_dict:
                    raise ValueError(
                        "Unassigned model tensors after ServerlessLLM load: "
                        f"{tuple(state_dict)}"
                    )

                for _, buffer in model.named_buffers(recurse=True):
                    if (
                        hasattr(buffer, "device")
                        and buffer.device.type != "cuda"
                        and torch.cuda.is_available()
                    ):
                        buffer.data = buffer.data.to(f"cuda:{device_id}")

                post_load_weights(model)
                gc.collect()
                return model.eval()

        return _Loader(load_config)


def save_sglang_state_dict(
    state_dict: Dict[str, Any], path: str, rank: int = 0
) -> str:
    """Persist a rank-local state dict in ServerlessLLM format."""
    from sllm_store.torch import save_dict

    rank_path = os.path.join(path, f"rank_{rank}")
    os.makedirs(rank_path, exist_ok=True)
    cpu_state = {}
    for key, tensor in _filter_subtensors(state_dict).items():
        cpu_state[key] = tensor.detach().cpu().contiguous()
    save_dict(cpu_state, rank_path)
    return rank_path

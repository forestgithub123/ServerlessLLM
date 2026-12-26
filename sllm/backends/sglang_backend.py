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
import asyncio
import gc
import os
import socket
import time
import uuid
from typing import Any, Dict, List, Optional

from sllm.backends.backend_utils import BackendStatus, SllmBackend
from sllm.backends.sglang_plugin import ensure_registered
from sllm.logger import init_logger
from sllm.pd.roles import (
    InstanceRole,
    parse_instance_role,
    sglang_disaggregation_mode,
)

logger = init_logger(__name__)

_ENGINE_PASSTHROUGH_KEYS = {
    "tp_size",
    "dp_size",
    "pp_size",
    "dtype",
    "mem_fraction_static",
    "trust_remote_code",
    "disable_cuda_graph",
    "disable_radix_cache",
    "chunked_prefill_size",
    "max_running_requests",
    "context_length",
    "quantization",
    "attention_backend",
    "sampling_backend",
    "random_seed",
    "log_level",
    "host",
    "port",
    "nccl_port",
    "base_gpu_id",
    "gpu_id_step",
    "dist_init_addr",
    "nnodes",
    "node_rank",
    "json_model_override_args",
    "enable_metrics",
    "decode_log_interval",
    "watchdog_timeout",
    "download_dir",
    "revision",
    "tokenizer_path",
    "tokenizer_mode",
    "skip_tokenizer_init",
    "load_format",
    "model_loader_extra_config",
    "disaggregation_mode",
    "disaggregation_transfer_backend",
    "disaggregation_bootstrap_port",
    "disaggregation_ib_device",
    "disaggregation_decode_allocation_policy",
}


def process_sglang_output(
    output: Dict[str, Any], model_name: str, request_id: str
) -> Dict[str, Any]:
    meta = output.get("meta_info", {}) if isinstance(output, dict) else {}
    text = ""
    if isinstance(output, dict):
        text = output.get("text", "")
        if not text and output.get("choices"):
            return output
    prompt_tokens = int(meta.get("prompt_tokens", 0) or 0)
    completion_tokens = int(meta.get("completion_tokens", 0) or 0)
    finish_reason = None
    finish_info = meta.get("finish_reason")
    if isinstance(finish_info, dict):
        finish_reason = finish_info.get("type")
    elif isinstance(finish_info, str):
        finish_reason = finish_info
    return {
        "id": request_id,
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model_name,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "logprobs": None,
                "finish_reason": finish_reason or "stop",
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
        "sllm_metrics": {
            "input_tokens": prompt_tokens,
            "output_tokens": completion_tokens,
            "e2e_latency_s": meta.get("e2e_latency"),
            "ttft_s": meta.get("ttft") or meta.get("time_to_first_token"),
        },
    }


class SglangBackend(SllmBackend):
    def __init__(
        self, model: str, backend_config: Optional[Dict[str, Any]] = None
    ) -> None:
        if backend_config is None:
            raise ValueError("Backend config is missing")

        self.model_name = model
        self.backend_config = backend_config
        self.status: BackendStatus = BackendStatus.UNINITIALIZED
        self.status_lock = asyncio.Lock()
        self.engine = None
        self.request_trace: Dict[str, Any] = {}
        self.trace_debug = backend_config.get("trace_debug", False)
        self.role = parse_instance_role(
            backend_config.get("role")
            or backend_config.get("disaggregation_mode")
        )
        self.bootstrap_host = (
            backend_config.get("bootstrap_host") or self._local_ip()
        )
        self.bootstrap_port = int(
            backend_config.get("disaggregation_bootstrap_port", 8998)
        )
        self.metrics_log: List[Dict[str, Any]] = []

        storage_path = os.getenv("STORAGE_PATH", os.path.expanduser("~/models"))
        load_format = backend_config.get("load_format")
        if load_format is not None:
            model_path = backend_config.get(
                "pretrained_model_name_or_path", model
            )
        else:
            model_path = os.path.join(storage_path, "sglang", model)
            load_format = "serverless_llm"

        engine_kwargs: Dict[str, Any] = {
            "model_path": model_path,
            "load_format": load_format,
        }
        dtype = backend_config.get("torch_dtype") or backend_config.get("dtype")
        if dtype is not None:
            engine_kwargs["dtype"] = dtype
        tp_size = backend_config.get("tp_size") or backend_config.get(
            "tensor_parallel_size"
        )
        if tp_size is not None:
            engine_kwargs["tp_size"] = tp_size

        for key in _ENGINE_PASSTHROUGH_KEYS:
            if key in backend_config and key not in engine_kwargs:
                engine_kwargs[key] = backend_config[key]

        engine_kwargs["disaggregation_mode"] = backend_config.get(
            "disaggregation_mode", sglang_disaggregation_mode(self.role)
        )
        if self.role == InstanceRole.PREFILL:
            engine_kwargs["disaggregation_bootstrap_port"] = self.bootstrap_port
            engine_kwargs.setdefault(
                "disaggregation_transfer_backend",
                backend_config.get(
                    "disaggregation_transfer_backend", "mooncake"
                ),
            )
        elif self.role == InstanceRole.DECODE:
            engine_kwargs.setdefault(
                "disaggregation_transfer_backend",
                backend_config.get(
                    "disaggregation_transfer_backend", "mooncake"
                ),
            )

        self.engine_kwargs = engine_kwargs
        logger.info(
            "Creating SGLang backend role=%s kwargs=%s",
            self.role.value,
            engine_kwargs,
        )

    @staticmethod
    def _local_ip() -> str:
        try:
            return socket.gethostbyname(socket.gethostname())
        except Exception:
            return "127.0.0.1"

    async def init_backend(self) -> None:
        async with self.status_lock:
            if self.status != BackendStatus.UNINITIALIZED:
                return
            ensure_registered()
            try:
                import sglang as sgl  # type: ignore
            except ImportError as exc:
                raise RuntimeError(
                    "SGLang is required for the sglang backend. "
                    "Install sglang==1.0.1 on GPU workers."
                ) from exc
            self.engine = sgl.Engine(**self.engine_kwargs)
            self.status = BackendStatus.RUNNING

    def _get_tokenizer(self) -> Optional[Any]:
        """Return the tokenizer used by the running SGLang engine, if any."""
        engine = self.engine
        if engine is None:
            return None
        tokenizer_manager = getattr(engine, "tokenizer_manager", None)
        tokenizer = getattr(tokenizer_manager, "tokenizer", None)
        if tokenizer is None:
            tokenizer = getattr(engine, "tokenizer", None)
        return tokenizer

    def _build_prompt(self, request_data: Dict[str, Any]) -> str:
        # A plain prompt is passed through unchanged.
        if request_data.get("prompt") is not None:
            return request_data.pop("prompt")
        request_data.pop("prompt", None)
        messages = request_data.pop("messages", []) or []

        def _content_to_text(content: Any) -> str:
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                # OpenAI-style content parts: keep the text parts only.
                return "".join(
                    part.get("text", "")
                    for part in content
                    if isinstance(part, dict)
                    and part.get("type", "text") == "text"
                )
            return "" if content is None else str(content)

        # Chat models: use the model's own chat template.
        tokenizer = self._get_tokenizer()
        if tokenizer is not None and getattr(tokenizer, "chat_template", None):
            try:
                normalized = [
                    {**m, "content": _content_to_text(m.get("content"))}
                    for m in messages
                    if isinstance(m, dict)
                ]
                return tokenizer.apply_chat_template(
                    normalized,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except Exception as exc:
                logger.warning(
                    "Failed to apply chat template, falling back to plain "
                    "message contents: %s",
                    exc,
                )

        # Base (non-chat) models: join the message contents only. Adding a
        # "role:" prefix makes completion models repeat the "role: text"
        # pattern instead of continuing the user's text.
        return "\n".join(
            _content_to_text(message.get("content"))
            for message in messages
            if isinstance(message, dict) and message.get("content") is not None
        )

    def _sampling_params(self, request_data: Dict[str, Any]) -> Dict[str, Any]:
        sampling_keys = {
            "temperature",
            "top_p",
            "top_k",
            "max_tokens",
            "max_new_tokens",
            "stop",
            "frequency_penalty",
            "presence_penalty",
            "n",
            "ignore_eos",
            "skip_special_tokens",
        }
        params = {}
        for key in list(request_data.keys()):
            if key in sampling_keys:
                params[key] = request_data.pop(key)
        if "max_tokens" in params and "max_new_tokens" not in params:
            params["max_new_tokens"] = params.pop("max_tokens")
        return params

    async def generate(self, request_data: Dict[str, Any]):
        async with self.status_lock:
            if self.status != BackendStatus.RUNNING:
                return {"error": "Engine is not running"}
        if request_data is None:
            return {"error": "Request data is missing"}
        if self.engine is None:
            return {"error": "Engine is not running"}

        request_data = dict(request_data)
        model_name = request_data.pop("model", self.model_name)
        request_id = request_data.pop("request_id", f"chatcmpl-{uuid.uuid4()}")
        prompt = self._build_prompt(request_data)
        input_ids = request_data.pop("input_tokens", None) or request_data.pop(
            "input_ids", None
        )
        sampling_params = self._sampling_params(request_data)

        generate_kwargs: Dict[str, Any] = {
            "sampling_params": sampling_params,
            "rid": request_id,
        }
        if input_ids is not None:
            generate_kwargs["input_ids"] = input_ids
        else:
            generate_kwargs["prompt"] = prompt

        for key in (
            "bootstrap_host",
            "bootstrap_port",
            "bootstrap_room",
            "disagg_prefill_dp_rank",
        ):
            if key in request_data:
                generate_kwargs[key] = request_data[key]

        started = time.time()
        self.request_trace[request_id] = {
            "prompt": prompt,
            "input_ids": input_ids,
            "started": started,
        }
        try:
            output = await self.engine.async_generate(**generate_kwargs)
        except Exception as exc:
            self.request_trace.pop(request_id, None)
            logger.error("SGLang generate failed: %s", exc)
            return {"error": f"SGLang generate failed: {exc}"}

        finished = time.time()
        if not self.trace_debug:
            self.request_trace.pop(request_id, None)

        if isinstance(output, list):
            output = output[0]
        response = process_sglang_output(output, model_name, request_id)
        response["sllm_metrics"].update(
            {
                "role": self.role.value,
                "arrival_time": started,
                "finish_time": finished,
                "latency_s": finished - started,
            }
        )
        self.metrics_log.append(response["sllm_metrics"])
        if len(self.metrics_log) > 256:
            self.metrics_log = self.metrics_log[-256:]
        return response

    async def encode(self, request_data: Dict[str, Any]):
        return {
            "error": "Embeddings are not implemented for the SGLang backend"
        }

    async def shutdown(self):
        async with self.status_lock:
            if self.status == BackendStatus.DELETING:
                return
            self.status = BackendStatus.DELETING
        if self.engine is not None:
            try:
                self.engine.shutdown()
            except Exception as exc:
                logger.warning("SGLang engine shutdown failed: %s", exc)
            self.engine = None
        self.request_trace.clear()
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    async def stop(self) -> None:
        async with self.status_lock:
            if self.status.value >= BackendStatus.STOPPING.value:
                return
            self.status = BackendStatus.STOPPING
        while self.request_trace:
            logger.info("Waiting for SGLang requests to finish")
            await asyncio.sleep(0.1)
        await self.shutdown()

    async def get_current_tokens(self) -> List[List[int]]:
        tokens: List[List[int]] = []
        for record in self.request_trace.values():
            input_ids = record.get("input_ids")
            if input_ids:
                tokens.append(list(input_ids))
        return tokens

    async def resume_kv_cache(self, request_datas: List[List[int]]) -> None:
        # PD KV transfer is handled by SGLang's disaggregation runtime, not
        # by ServerlessLLM live-migration resume.
        tasks = [
            self.generate({"input_tokens": request_data, "max_tokens": 1})
            for request_data in request_datas
        ]
        if tasks:
            await asyncio.gather(*tasks)

    async def get_status(self) -> Dict[str, Any]:
        return {
            "status": self.status.name,
            "role": self.role.value,
            "bootstrap_host": self.bootstrap_host,
            "bootstrap_port": self.bootstrap_port,
            "disaggregation_mode": self.engine_kwargs.get(
                "disaggregation_mode", "null"
            ),
            "inflight_requests": len(self.request_trace),
            "model": self.model_name,
        }

    async def get_metrics(self) -> Dict[str, Any]:
        return {
            "role": self.role.value,
            "inflight_requests": len(self.request_trace),
            "recent": list(self.metrics_log[-32:]),
        }

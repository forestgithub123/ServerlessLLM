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
import importlib
import logging
import os
import shutil
from typing import Optional

import ray

logger = logging.getLogger("ray")


# def get_directory_size(directory):
#     total_size = 0
#     for dirpath, dirnames, filenames in os.walk(directory):
#         for filename in filenames:
#             file_path = os.path.join(dirpath, filename)
#             if not os.path.islink(file_path):
#                 total_size += os.path.getsize(file_path)
#     return total_size


@ray.remote(num_cpus=1)
def download_transformers_model(
    model_name: str,
    pretrained_model_name_or_path: str,
    torch_dtype: str,
    hf_model_class: str,
) -> bool:
    storage_path = os.getenv("STORAGE_PATH", os.path.expanduser("~/models"))
    model_path = os.path.join(storage_path, "transformers", model_name)
    tokenizer_path = os.path.join(
        storage_path, "transformers", model_name, "tokenizer"
    )

    if os.path.exists(model_path):
        logger.info(f"{model_path} already exists")
        return True

    import torch
    from transformers import AutoTokenizer

    torch_dtype = getattr(torch, torch_dtype)
    if torch_dtype is None:
        raise ValueError(f"Invalid torch_dtype: {torch_dtype}")

    logger.info(f"Downloading {model_path}")

    module = importlib.import_module("transformers")
    hf_model_cls = getattr(module, hf_model_class)
    model = hf_model_cls.from_pretrained(
        pretrained_model_name_or_path,
        torch_dtype=torch_dtype,
        trust_remote_code=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    from sllm_store.transformers import save_model

    logger.info(f"Saving {model_path}")
    try:
        save_model(model, model_path)
        tokenizer.save_pretrained(tokenizer_path)
    except Exception as e:
        logger.error(f"Failed to save {model_path}: {e}")
        # shutil.rmtree(model_path)  # TODO: deal with error in save_model
        raise RuntimeError(
            f"Failed to save {model_name} for transformer backend: {e}"
        )

    # model_size = get_directory_size(model_path)
    # logger.info(f"{model_name} (size: {model_size}) downloaded")

    return True


@ray.remote(num_cpus=1)
def download_lora_adapter(
    base_model_name: str,
    adapter_name: str,
    adapter_name_or_path: str,
    hf_model_class: str,
    torch_dtype: str,
) -> bool:
    storage_path = os.getenv("STORAGE_PATH", os.path.expanduser("~/models"))
    adapter_path = os.path.join(
        storage_path, "transformers", adapter_name_or_path
    )

    if os.path.exists(adapter_path):
        logger.info(f"{adapter_path} already exists")
        return True

    import torch

    torch_dtype = getattr(torch, torch_dtype)
    if torch_dtype is None:
        raise ValueError(f"Invalid torch_dtype: {torch_dtype}")

    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(
        os.path.join(storage_path, "transformers", base_model_name),
        trust_remote_code=True,
    )
    config.torch_dtype = torch_dtype
    module = importlib.import_module("transformers")
    hf_model_cls = getattr(module, hf_model_class)
    base_model = hf_model_cls.from_config(
        config,
        trust_remote_code=True,
    ).to(config.torch_dtype)

    logger.info(f"Downloading {adapter_path}")
    from peft import PeftModel

    try:
        model = PeftModel.from_pretrained(base_model, adapter_name_or_path)
    except Exception as e:
        logger.error(f"Failed to load adapter: {e}")
        raise RuntimeError(f"LoRA adapter load failed: {e}")

    from sllm_store.transformers import save_lora

    logger.info(f"Saving {adapter_path}")
    try:
        save_lora(model, adapter_path)
    except Exception as e:
        logger.error(f"Failed to save {adapter_path}: {e}")
        # shutil.rmtree(model_path)  # TODO: deal with error in save_model
        raise RuntimeError(
            f"Failed to save {adapter_name} for transformer backend: {e}"
        )

    return True


class VllmModelDownloader:
    def __init__(self):
        pass

    def download_vllm_model(
        self,
        model_name: str,
        pretrained_model_name_or_path: str,
        torch_dtype: str,
        tensor_parallel_size: int = 1,
        pattern: Optional[str] = None,
        max_size: Optional[int] = None,
    ):
        import gc
        from tempfile import TemporaryDirectory

        import torch
        from huggingface_hub import snapshot_download
        from vllm import LLM

        # set the storage path
        storage_path = os.getenv("STORAGE_PATH", os.path.expanduser("~/models"))
        model_path = os.path.join(storage_path, "vllm", model_name)
        if os.path.exists(model_path):
            logger.info(f"{model_path} already exists")
            return

        cache_dir = TemporaryDirectory()
        try:
            if os.path.exists(pretrained_model_name_or_path):
                input_dir = pretrained_model_name_or_path
            else:
                # download from huggingface
                input_dir = snapshot_download(
                    model_name,
                    cache_dir=cache_dir.name,
                    allow_patterns=[
                        "*.safetensors",
                        "*.bin",
                        "*.json",
                        "*.txt",
                    ],
                )
            logger.info(f"Loading model from {input_dir}")

            # load models from the input directory
            llm_writer = LLM(
                model=input_dir,
                download_dir=input_dir,
                dtype=torch_dtype,
                tensor_parallel_size=tensor_parallel_size,
                num_gpu_blocks_override=1,
                enforce_eager=True,
                max_model_len=1,
            )
            # model_executer = llm_writer.llm_engine.model_executor #V0
            model_executer = llm_writer.llm_engine.engine_core  # For engine V1
            # save the models in the ServerlessLLM format
            model_executer.save_serverless_llm_state(
                path=model_path, pattern=pattern, max_size=max_size
            )
            for file in os.listdir(input_dir):
                # Copy the metadata files into the output directory
                if os.path.splitext(file)[1] not in (
                    ".bin",
                    ".pt",
                    ".safetensors",
                ):
                    src_path = os.path.join(input_dir, file)
                    dest_path = os.path.join(model_path, file)
                    logger.info(src_path)
                    logger.info(dest_path)
                    if os.path.isdir(src_path):
                        shutil.copytree(src_path, dest_path)
                    else:
                        shutil.copy(src_path, dest_path)
            del model_executer
            del llm_writer
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
        except Exception as e:
            logger.info(f"An error occurred while saving the model: {e}")
            # remove the output dir
            shutil.rmtree(os.path.join(storage_path, "vllm", model_name))
            raise RuntimeError(
                f"Failed to save {model_name} for vllm backend: {e}"
            )
        finally:
            cache_dir.cleanup()


class SglangModelDownloader:
    def __init__(self):
        pass

    def download_sglang_model(
        self,
        model_name: str,
        pretrained_model_name_or_path: str,
        torch_dtype: str,
        tensor_parallel_size: int = 1,
    ):
        """Convert a HuggingFace checkpoint into sllm-store format for SGLang.

        GPU workers load the model with SGLang's default loader so parameter
        names match the serving runtime, then persist per-rank shards.
        """
        import gc
        from tempfile import TemporaryDirectory

        import torch
        from huggingface_hub import snapshot_download

        storage_path = os.getenv("STORAGE_PATH", os.path.expanduser("~/models"))
        model_path = os.path.join(storage_path, "sglang", model_name)
        if os.path.exists(model_path):
            logger.info(f"{model_path} already exists")
            return

        cache_dir = TemporaryDirectory()
        try:
            if os.path.exists(pretrained_model_name_or_path):
                input_dir = pretrained_model_name_or_path
            else:
                input_dir = snapshot_download(
                    pretrained_model_name_or_path,
                    cache_dir=cache_dir.name,
                    allow_patterns=[
                        "*.safetensors",
                        "*.bin",
                        "*.json",
                        "*.txt",
                        "*.model",
                    ],
                )
            os.makedirs(model_path, exist_ok=True)
            for file in os.listdir(input_dir):
                if os.path.splitext(file)[1] not in (
                    ".bin",
                    ".pt",
                    ".safetensors",
                ):
                    src_path = os.path.join(input_dir, file)
                    dest_path = os.path.join(model_path, file)
                    if os.path.isdir(src_path):
                        shutil.copytree(src_path, dest_path)
                    else:
                        shutil.copy(src_path, dest_path)

            self._save_sglang_ranks(
                input_dir,
                model_path,
                torch_dtype,
                tensor_parallel_size,
            )
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
        except Exception as e:
            logger.info(f"An error occurred while saving the model: {e}")
            shutil.rmtree(model_path, ignore_errors=True)
            raise RuntimeError(
                f"Failed to save {model_name} for sglang backend: {e}"
            )
        finally:
            cache_dir.cleanup()

    def _save_sglang_ranks(
        self,
        input_dir: str,
        model_path: str,
        torch_dtype: str,
        tensor_parallel_size: int,
    ):
        import socket

        from sllm.backends.sglang_loader import save_sglang_state_dict

        try:
            from sglang.srt.configs.device_config import (  # type: ignore
                DeviceConfig,
            )
            from sglang.srt.configs.load_config import (
                LoadConfig,  # type: ignore
            )
            from sglang.srt.configs.model_config import (  # type: ignore
                ModelConfig,
            )
            from sglang.srt.distributed.bootstrap import (  # type: ignore
                init_parallel_runtime,
            )
            from sglang.srt.model_loader.loader import (  # type: ignore
                get_model_loader,
            )
            from sglang.srt.runtime_context import (  # type: ignore
                SpawnRanks,
                publish,
            )
            from sglang.srt.server_args import ServerArgs  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "SGLang must be installed on the worker to convert "
                "checkpoints for the sglang backend"
            ) from exc

        # SGLang 1.0 requires published parallel config + process groups
        # before constructing models (pp_group / tp_group). Conversion is
        # single-process TP=1; shards are duplicated per requested rank.
        device = "cuda" if __import__("torch").cuda.is_available() else "cpu"
        server_args = ServerArgs(
            model_path=input_dir,
            tp_size=1,
            trust_remote_code=True,
            dtype=torch_dtype,
            mem_fraction_static=0.2,
            disable_cuda_graph=True,
            log_level="error",
            base_gpu_id=0,
        )
        publish(
            server_args,
            role="scheduler",
            ranks=SpawnRanks(world_rank=0, dp_rank=0, gpu_id=0),
        )
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        dist_port = sock.getsockname()[1]
        sock.close()
        init_parallel_runtime(
            server_args=server_args, device=device, dist_port=dist_port
        )

        model_config = ModelConfig(
            model_path=input_dir,
            trust_remote_code=True,
            dtype=torch_dtype,
        )
        load_config = LoadConfig(load_format="auto")
        loader = get_model_loader(load_config, model_config)
        model = loader.load_model(
            model_config=model_config,
            device_config=DeviceConfig(device=device),
        )
        state_dict = {key: tensor for key, tensor in model.state_dict().items()}
        for rank in range(max(int(tensor_parallel_size), 1)):
            save_sglang_state_dict(state_dict, model_path, rank=rank)
        del model

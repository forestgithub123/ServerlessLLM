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
"""SGLang general plugin that registers the ServerlessLLM weight loader.

Discovered through the ``sglang.srt.plugins`` entry point so both the Engine
process and spawned scheduler workers pick it up. Scheduler processes call
``load_plugins()`` after spawn, which is required because monkey patches from
the parent interpreter are not inherited.
"""

from sllm.backends.sglang_loader import (
    SERVERLESS_LLM_LOAD_FORMAT,
    ServerlessLLMModelLoader,
)
from sllm.logger import init_logger

logger = init_logger(__name__)

_REGISTERED = False


def _add_load_format_choice() -> None:
    try:
        from sglang.srt.arg_groups.choices import (  # type: ignore
            LOAD_FORMAT_CHOICES,
            add_load_format_choices,
        )
    except ImportError:
        try:
            from sglang.srt.server_args import (  # type: ignore
                LOAD_FORMAT_CHOICES,
            )
        except ImportError:
            logger.warning(
                "SGLang is not installed; skip load-format registration"
            )
            return
        add_load_format_choices = LOAD_FORMAT_CHOICES.extend

    if SERVERLESS_LLM_LOAD_FORMAT not in LOAD_FORMAT_CHOICES:
        add_load_format_choices([SERVERLESS_LLM_LOAD_FORMAT])


def _verify_load_format_around(original, self):
    load_format = getattr(self, "load_format", None)
    if (
        isinstance(load_format, str)
        and load_format.lower() == SERVERLESS_LLM_LOAD_FORMAT
    ):
        # Keep the custom format as a string. SGLang's LoadFormat enum does
        # not include serverless_llm; get_model_loader is hooked below.
        self.load_format = SERVERLESS_LLM_LOAD_FORMAT
        extra = getattr(self, "model_loader_extra_config", None) or {}
        if isinstance(extra, str):
            import json

            self.model_loader_extra_config = json.loads(extra)
        if getattr(self, "ignore_patterns", None) is None:
            self.ignore_patterns = ["original/**/*"]
        return None
    return original(self)


def _get_model_loader_around(original, load_config, model_config=None):
    load_format = getattr(load_config, "load_format", None)
    format_value = getattr(load_format, "value", load_format)
    if format_value == SERVERLESS_LLM_LOAD_FORMAT:
        return ServerlessLLMModelLoader(load_config)
    if model_config is None:
        return original(load_config)
    return original(load_config, model_config)


def register() -> None:
    """Entry point invoked by SGLang ``load_plugins()``."""
    global _REGISTERED
    if _REGISTERED:
        return

    _add_load_format_choice()

    try:
        from sglang.srt.plugins.hook_registry import (  # type: ignore
            HookRegistry,
            HookType,
        )
    except ImportError:
        logger.warning(
            "SGLang plugin hooks are unavailable; loader will not register"
        )
        _REGISTERED = True
        return

    HookRegistry.register(
        "sglang.srt.configs.load_config.LoadConfig._verify_load_format",
        _verify_load_format_around,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.model_loader.loader.get_model_loader",
        _get_model_loader_around,
        HookType.AROUND,
    )
    _REGISTERED = True
    logger.info("Registered ServerlessLLM SGLang model loader plugin")


def ensure_registered() -> None:
    """Best-effort registration for processes that construct Engine directly."""
    register()
    try:
        from sglang.srt.plugins.hook_registry import (  # type: ignore
            HookRegistry,
        )

        HookRegistry.apply_hooks()
    except Exception:
        # apply_hooks is also invoked by load_plugins(); ignore if SGLang is
        # absent or hooks were already applied.
        pass

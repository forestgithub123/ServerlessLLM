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
from typing import Any, Dict


def _desired_from_load(load: int, target: int, min_n: int, max_n: int) -> int:
    target = max(int(target), 1)
    desired = (int(load) + target - 1) // target
    return min(int(max_n), max(int(min_n), desired))


async def pd_auto_scaler(
    metrics: Dict[str, Any], auto_scaling_config: Dict[str, Any]
) -> Dict[str, int]:
    """Role-aware desired replica counts for prefill and decode pools.

    The default policy is concurrency-based so existing deployments keep a
    familiar control loop. TokenScale can replace this function: ``metrics``
    already includes token rates and per-stage timings from
    ``PdMetricsCollector.snapshot()``.
    """

    policy = auto_scaling_config.get("policy", "concurrency")
    request_count = int(metrics.get("request_count", 0))
    prefill_cfg = auto_scaling_config.get("prefill", {}) or {}
    decode_cfg = auto_scaling_config.get("decode", {}) or {}
    convertible_cfg = auto_scaling_config.get("convertible", {}) or {}

    if policy == "token_velocity":
        # Placeholder hook: until TokenScale lands, size pools from token
        # arrival using the same concurrency clamp so the control plane can
        # already consume token metrics without changing replica math.
        input_rate = float(metrics.get("input_token_rate", 0.0) or 0.0)
        output_rate = float(metrics.get("output_token_rate", 0.0) or 0.0)
        prefill_target = float(
            prefill_cfg.get(
                "token_target", auto_scaling_config.get("target", 1)
            )
        )
        decode_target = float(
            decode_cfg.get("token_target", auto_scaling_config.get("target", 1))
        )
        prefill_load = int(input_rate / prefill_target) if prefill_target else 0
        decode_load = int(output_rate / decode_target) if decode_target else 0
        prefill_load = max(prefill_load, request_count)
        decode_load = max(decode_load, request_count)
    else:
        prefill_load = int(metrics.get("prefill_request_count", request_count))
        decode_load = int(metrics.get("decode_request_count", request_count))

    desired_prefill = _desired_from_load(
        prefill_load,
        prefill_cfg.get("target", auto_scaling_config.get("target", 1)),
        prefill_cfg.get(
            "min_instances", auto_scaling_config.get("min_instances", 1)
        ),
        prefill_cfg.get(
            "max_instances", auto_scaling_config.get("max_instances", 10)
        ),
    )
    desired_decode = _desired_from_load(
        decode_load,
        decode_cfg.get("target", auto_scaling_config.get("target", 1)),
        decode_cfg.get(
            "min_instances", auto_scaling_config.get("min_instances", 1)
        ),
        decode_cfg.get(
            "max_instances", auto_scaling_config.get("max_instances", 10)
        ),
    )
    desired_convertible = _desired_from_load(
        0,
        convertible_cfg.get("target", 1),
        convertible_cfg.get("min_instances", 0),
        convertible_cfg.get("max_instances", 0),
    )
    return {
        "prefill": desired_prefill,
        "decode": desired_decode,
        "convertible": desired_convertible,
    }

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
import math
import time
from collections import deque
from typing import Any, Deque, Dict, Mapping, Optional, Tuple

from sllm.pd.capacity import (
    CapacityProfile,
    obtain_capacity,
    profile_from_scaling_config,
)


def _desired_from_load(load: int, target: int, min_n: int, max_n: int) -> int:
    target = max(int(target), 1)
    desired = (int(load) + target - 1) // target
    return min(int(max_n), max(int(min_n), desired))


def _clamp(value: int, min_n: int, max_n: int) -> int:
    return min(int(max_n), max(int(min_n), int(value)))


def tokenscale_enabled(auto_scaling_config: Optional[Mapping[str, Any]]) -> bool:
    if not auto_scaling_config:
        return False
    policy = str(auto_scaling_config.get("policy") or "concurrency").lower()
    if policy == "token_velocity":
        return True
    tokenscale_cfg = auto_scaling_config.get("tokenscale") or {}
    return bool(tokenscale_cfg.get("enabled"))


def prefill_instances_needed(
    input_token_rate: float,
    prefill_velocity: float,
    provision_ratio: float = 1.0,
) -> int:
    """Official KPA prefill sizing: ceil(tps / prefill velocity)."""
    velocity = float(prefill_velocity)
    if velocity <= 0:
        return 0
    ratio = float(provision_ratio) if provision_ratio else 1.0
    target = int(math.ceil(velocity / ratio))
    target = max(target, 1)
    metric = int(float(input_token_rate))
    if metric <= 0:
        return 0
    return (metric + target - 1) // target


def decode_instances_needed(
    bucket_token_rates: Mapping[str, float],
    profile: CapacityProfile,
    provision_ratio: float = 1.0,
) -> Tuple[int, float]:
    """Official decode sizing: round(sum(bucket_rate / bucket_velocity))."""
    ratio = float(provision_ratio) if provision_ratio else 1.0
    needed = 0.0
    for key, token_rate in (bucket_token_rates or {}).items():
        rate = float(token_rate or 0.0)
        if rate <= 0:
            continue
        try:
            velocity = obtain_capacity(profile, key) / ratio
        except (KeyError, ValueError):
            continue
        if velocity <= 0:
            continue
        needed += rate / velocity
    return int(round(needed)), needed


class StabilizationWindow:
    """Keep the max desired replica count over a recent time window."""

    def __init__(self, window_s: float):
        self.window_s = max(float(window_s), 0.0)
        self.samples: Deque[Tuple[float, int]] = deque()

    def add_and_max(self, now: float, value: int) -> int:
        value = int(value)
        if self.window_s <= 0:
            return value
        cutoff = float(now) - self.window_s
        while self.samples and self.samples[0][0] < cutoff:
            self.samples.popleft()
        self.samples.append((float(now), value))
        return max(sample[1] for sample in self.samples)


def apply_scale_guards(
    needed: int,
    *,
    min_instances: int,
    max_instances: int,
    last_request_time: Optional[float],
    now: float,
    grace_period_s: float,
    window: Optional[StabilizationWindow] = None,
) -> int:
    needed = _clamp(needed, min_instances, max_instances)
    if (
        last_request_time is not None
        and grace_period_s > 0
        and (float(now) - float(last_request_time)) < float(grace_period_s)
    ):
        needed = max(needed, 1)
        needed = min(needed, int(max_instances))
    if window is not None:
        needed = window.add_and_max(now, needed)
        needed = _clamp(needed, min_instances, max_instances)
        if (
            last_request_time is not None
            and grace_period_s > 0
            and (float(now) - float(last_request_time)) < float(grace_period_s)
        ):
            needed = max(needed, 1)
    return needed


def convert_instance_target(
    auto_scaling_config: Mapping[str, Any],
) -> int:
    convertible_cfg = auto_scaling_config.get("convertible", {}) or {}
    if "convert_instance" in auto_scaling_config:
        return max(int(auto_scaling_config.get("convert_instance") or 0), 0)
    tokenscale_cfg = auto_scaling_config.get("tokenscale") or {}
    if "convert_instance" in tokenscale_cfg:
        return max(int(tokenscale_cfg.get("convert_instance") or 0), 0)
    return max(int(convertible_cfg.get("min_instances", 0) or 0), 0)


async def pd_auto_scaler(
    metrics: Dict[str, Any], auto_scaling_config: Dict[str, Any]
) -> Dict[str, int]:
    """Role-aware desired replica counts for prefill and decode pools.

    The default policy is concurrency-based so existing deployments keep a
    familiar control loop. ``policy: token_velocity`` switches to TokenScale
    Token Velocity sizing.
    """

    policy = auto_scaling_config.get("policy", "concurrency")
    request_count = int(metrics.get("request_count", 0))
    prefill_cfg = auto_scaling_config.get("prefill", {}) or {}
    decode_cfg = auto_scaling_config.get("decode", {}) or {}
    convertible_cfg = auto_scaling_config.get("convertible", {}) or {}

    if tokenscale_enabled(auto_scaling_config) or policy == "token_velocity":
        return _token_velocity_desired(metrics, auto_scaling_config)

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


def _token_velocity_desired(
    metrics: Dict[str, Any], auto_scaling_config: Dict[str, Any]
) -> Dict[str, int]:
    prefill_cfg = auto_scaling_config.get("prefill", {}) or {}
    decode_cfg = auto_scaling_config.get("decode", {}) or {}
    profile = metrics.get("capacity_profile")
    if not isinstance(profile, CapacityProfile):
        profile = profile_from_scaling_config(auto_scaling_config)
    if profile is None:
        raise ValueError(
            "token_velocity policy requires a measured capacity_profile"
        )

    provision_ratio = float(
        auto_scaling_config.get("provision_ratio", 1.0) or 1.0
    )
    input_rate = float(
        metrics.get(
            "arrival_input_token_rate", metrics.get("input_token_rate", 0.0)
        )
        or 0.0
    )
    bucket_rates = metrics.get("bucket_token_rates") or {}
    now = float(metrics.get("now", time.time()))
    last_request_time = metrics.get("last_request_time")
    grace = float(
        auto_scaling_config.get("scale_down_to_zero_grace_period", 30) or 0
    )

    prefill_needed = prefill_instances_needed(
        input_rate, profile.prefill, provision_ratio
    )
    decode_needed, _ = decode_instances_needed(
        bucket_rates, profile, provision_ratio
    )

    windows = metrics.get("stabilization_windows") or {}
    prefill_window = windows.get("prefill")
    decode_window = windows.get("decode")

    desired_prefill = apply_scale_guards(
        prefill_needed,
        min_instances=int(
            prefill_cfg.get(
                "min_instances", auto_scaling_config.get("min_instances", 1)
            )
        ),
        max_instances=int(
            prefill_cfg.get(
                "max_instances", auto_scaling_config.get("max_instances", 10)
            )
        ),
        last_request_time=last_request_time,
        now=now,
        grace_period_s=grace,
        window=prefill_window,
    )
    desired_decode = apply_scale_guards(
        decode_needed,
        min_instances=int(
            decode_cfg.get(
                "min_instances", auto_scaling_config.get("min_instances", 1)
            )
        ),
        max_instances=int(
            decode_cfg.get(
                "max_instances", auto_scaling_config.get("max_instances", 10)
            )
        ),
        last_request_time=last_request_time,
        now=now,
        grace_period_s=grace,
        window=decode_window,
    )
    desired_convertible = convert_instance_target(auto_scaling_config)
    convertible_cfg = auto_scaling_config.get("convertible", {}) or {}
    max_convertible = int(
        convertible_cfg.get("max_instances", desired_convertible)
        or desired_convertible
    )
    if max_convertible > 0:
        desired_convertible = min(desired_convertible, max_convertible)
    return {
        "prefill": desired_prefill,
        "decode": desired_decode,
        "convertible": desired_convertible,
        "decode_needed_raw": decode_needed,
        "prefill_needed_raw": prefill_needed,
    }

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
"""Burst detection and convertible-decoder routing decisions.

The official TokenScale gateway treats the current one-second input-token
count as a burst when it exceeds prefill capacity but still fits in
prefill capacity plus convertible prefill capacity. Prefill is skipped
only when a convertible instance is selected and the warmup period has
elapsed.
"""
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class ConvertibleRouteDecision:
    use_convertible: bool
    skip_prefill: bool
    reason: str


def prefill_capacity(prefill_instances: int, prefill_velocity: float) -> float:
    return max(int(prefill_instances), 0) * float(prefill_velocity)


def convertible_capacity(
    convert_instances: int, convertible_prefill: float
) -> float:
    return max(int(convert_instances), 0) * float(convertible_prefill)


def check_prefill_capacity_exceed(
    current_tps: float,
    prefill_instances: int,
    prefill_velocity: float,
    convert_instances: int,
    convertible_prefill: float,
) -> bool:
    """Match official ``CheckPrefillCapacityExceed``.

    ``current_tps`` is the input-token count accumulated in the current
    one-second window, including the request that just arrived.
    """
    offered = float(current_tps)
    prefill_cap = prefill_capacity(prefill_instances, prefill_velocity)
    convert_cap = convertible_capacity(convert_instances, convertible_prefill)
    return offered > prefill_cap and offered < (prefill_cap + convert_cap)


def warmup_elapsed(
    first_request_time: Optional[float],
    now: float,
    warmup_s: float,
) -> bool:
    if first_request_time is None:
        return False
    return (float(now) - float(first_request_time)) >= float(warmup_s)


def decide_convertible_route(
    *,
    tokenscale_enabled: bool,
    prefill_capacity_exceed: bool,
    convertible_available: bool,
    warmup_ready: bool,
) -> ConvertibleRouteDecision:
    """Decide whether this request should run entirely on a convertible.

    Convertible instances in this fork are unified SGLang engines, so they
    cannot join the decode side of a PD pair. They are selected only when
    the request will skip prefill and run prefill+decode locally.
    """
    if not tokenscale_enabled:
        return ConvertibleRouteDecision(
            False, False, "tokenscale_disabled"
        )
    if not prefill_capacity_exceed:
        return ConvertibleRouteDecision(False, False, "prefill_within_capacity")
    if not warmup_ready:
        return ConvertibleRouteDecision(False, False, "convertible_warmup")
    if not convertible_available:
        return ConvertibleRouteDecision(
            False, False, "no_convertible_available"
        )
    return ConvertibleRouteDecision(
        True, True, "prefill_overload_convertible"
    )

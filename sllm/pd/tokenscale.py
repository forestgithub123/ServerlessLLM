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
"""Runtime state for opt-in TokenScale control on the PD router."""
from typing import Any, Dict, Mapping, Optional

from sllm.logger import init_logger
from sllm.pd.autoscaler import (
    StabilizationWindow,
    convert_instance_target,
    tokenscale_enabled,
)
from sllm.pd.burst import (
    check_prefill_capacity_exceed,
    decide_convertible_route,
    warmup_elapsed,
)
from sllm.pd.capacity import (
    CapacityProfile,
    profile_from_scaling_config,
    request_output_length,
)

logger = init_logger(__name__)


class TokenScaleRuntime:
    def __init__(
        self,
        auto_scaling_config: Mapping[str, Any],
        pd_config: Optional[Mapping[str, Any]] = None,
    ):
        self.auto_scaling_config = dict(auto_scaling_config or {})
        self.pd_config = dict(pd_config or {})
        self.enabled = tokenscale_enabled(self.auto_scaling_config)
        self.profile: Optional[CapacityProfile] = None
        self.prefill_window = StabilizationWindow(0)
        self.decode_window = StabilizationWindow(0)
        self.convert_instance = 0
        self.convert_max_request = 0
        self.warmup_s = 60.0
        self.min_life_time = 0.0
        if self.enabled:
            self._configure()

    def _configure(self) -> None:
        tokenscale_cfg = dict(self.pd_config.get("tokenscale") or {})
        tokenscale_cfg.update(self.auto_scaling_config.get("tokenscale") or {})
        self.profile = profile_from_scaling_config(
            self.auto_scaling_config, self.pd_config
        )
        if self.profile is None:
            raise ValueError(
                "TokenScale policy token_velocity requires capacity_profile"
            )
        window_s = float(
            self.auto_scaling_config.get(
                "stabilization_window_seconds",
                tokenscale_cfg.get("stabilization_window_seconds", 10),
            )
            or 0
        )
        self.prefill_window = StabilizationWindow(window_s)
        self.decode_window = StabilizationWindow(window_s)
        self.convert_instance = convert_instance_target(
            self.auto_scaling_config
        )
        self.convert_max_request = int(
            self.auto_scaling_config.get(
                "convert_max_request",
                tokenscale_cfg.get("convert_max_request", 8),
            )
            or 0
        )
        self.warmup_s = float(
            self.auto_scaling_config.get(
                "convertible_warmup_s",
                tokenscale_cfg.get("convertible_warmup_s", 60),
            )
        )
        self.min_life_time = float(
            self.auto_scaling_config.get(
                "min_life_time", tokenscale_cfg.get("min_life_time", 0)
            )
            or 0
        )
        if self.profile.placeholder:
            logger.warning(
                "TokenScale is using a PLACEHOLDER capacity profile (%s). "
                "Measure Token Velocity on the target model and GPU before "
                "trusting replica counts.",
                self.profile.source_path or self.profile.model or "inline",
            )
        logger.info(
            "TokenScale enabled: profile=%s prefill_velocity=%.1f "
            "convertible_prefill=%.1f convert_instance=%s "
            "convert_max_request=%s warmup_s=%.1f placeholder=%s",
            self.profile.source_path or "inline",
            self.profile.prefill,
            self.profile.convertible_prefill,
            self.convert_instance,
            self.convert_max_request,
            self.warmup_s,
            self.profile.placeholder,
        )

    def output_length(self, request_data: Mapping[str, Any]) -> int:
        default = None
        if self.profile is not None and self.profile.output_buckets:
            default = self.profile.output_buckets[0]
        return request_output_length(request_data, default=default)

    def burst_state(
        self,
        metrics: Mapping[str, Any],
        prefill_instances: int,
        convertible_instances: int,
        now: float,
    ) -> Dict[str, Any]:
        if not self.enabled or self.profile is None:
            return {
                "prefill_capacity_exceed": False,
                "warmup_ready": False,
                "current_window_input_tokens": 0,
            }
        current_tps = float(
            metrics.get("current_window_input_tokens", 0) or 0
        )
        convert_n = max(int(convertible_instances), self.convert_instance)
        exceed = check_prefill_capacity_exceed(
            current_tps,
            prefill_instances,
            self.profile.prefill,
            convert_n,
            self.profile.convertible_prefill,
        )
        ready = warmup_elapsed(
            metrics.get("first_request_time"), now, self.warmup_s
        )
        return {
            "prefill_capacity_exceed": exceed,
            "warmup_ready": ready,
            "current_window_input_tokens": current_tps,
            "prefill_capacity": prefill_instances * self.profile.prefill,
            "convertible_capacity": convert_n
            * self.profile.convertible_prefill,
        }

    def route_decision(
        self,
        burst: Mapping[str, Any],
        convertible_available: bool,
    ):
        return decide_convertible_route(
            tokenscale_enabled=self.enabled,
            prefill_capacity_exceed=bool(
                burst.get("prefill_capacity_exceed")
            ),
            convertible_available=convertible_available,
            warmup_ready=bool(burst.get("warmup_ready")),
        )

    def scaler_metrics(self, snapshot: Dict[str, Any]) -> Dict[str, Any]:
        payload = dict(snapshot)
        payload["capacity_profile"] = self.profile
        payload["stabilization_windows"] = {
            "prefill": self.prefill_window,
            "decode": self.decode_window,
        }
        return payload

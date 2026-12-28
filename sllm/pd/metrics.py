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
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Any, Deque, Dict, List, Optional

from sllm.pd.capacity import CapacityProfile, predict_request_type


@dataclass
class RequestStageMetrics:
    """Per-request, per-stage timings for Token Velocity autoscaling."""

    request_id: str
    arrival_time: float
    input_tokens: int = 0
    output_tokens: int = 0
    prefill_instance_id: Optional[str] = None
    decode_instance_id: Optional[str] = None
    prefill_start: Optional[float] = None
    prefill_end: Optional[float] = None
    kv_transfer_start: Optional[float] = None
    kv_transfer_end: Optional[float] = None
    decode_start: Optional[float] = None
    decode_end: Optional[float] = None
    finish_time: Optional[float] = None
    role_path: str = "monolithic"
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload["prefill_latency_s"] = _delta(
            self.prefill_start, self.prefill_end
        )
        payload["decode_latency_s"] = _delta(self.decode_start, self.decode_end)
        payload["kv_transfer_latency_s"] = _delta(
            self.kv_transfer_start, self.kv_transfer_end
        )
        payload["e2e_latency_s"] = _delta(self.arrival_time, self.finish_time)
        if payload["prefill_latency_s"] and self.input_tokens:
            payload["prefill_tokens_per_s"] = (
                self.input_tokens / payload["prefill_latency_s"]
            )
        else:
            payload["prefill_tokens_per_s"] = None
        if payload["decode_latency_s"] and self.output_tokens:
            payload["decode_tokens_per_s"] = (
                self.output_tokens / payload["decode_latency_s"]
            )
        else:
            payload["decode_tokens_per_s"] = None
        return payload


def _delta(start: Optional[float], end: Optional[float]) -> Optional[float]:
    if start is None or end is None:
        return None
    return max(0.0, end - start)


class ArrivalTokenMeter:
    """One-second arrival-time token counters used by TokenScale.

    Official TokenScale adds tokens when a request arrives, then publishes
    per-second rates on a one-second ticker. Burst detection reads the
    still-open window, so a spike is visible before the second ends.
    Decode buckets accumulate ``input_length + output_bucket``.
    """

    def __init__(
        self,
        profile: Optional[CapacityProfile] = None,
        window_s: float = 1.0,
    ):
        self.profile = profile
        self.window_s = float(window_s) if window_s > 0 else 1.0
        self.window_start: Optional[float] = None
        self.input_buffer = 0
        self.request_buffer = 0
        self.bucket_buffers: Dict[str, int] = {}
        if profile is not None:
            self.bucket_buffers = {key: 0 for key in profile.bucket_keys()}
        self.input_token_rate = 0.0
        self.request_rate = 0.0
        self.bucket_token_rates: Dict[str, float] = {
            key: 0.0 for key in self.bucket_buffers
        }
        self.last_request_time: Optional[float] = None
        self.first_request_time: Optional[float] = None

    def record_arrival(
        self,
        input_tokens: int,
        output_length: int,
        now: Optional[float] = None,
    ) -> Dict[str, Any]:
        now = time.time() if now is None else float(now)
        self._roll(now)
        if self.first_request_time is None:
            self.first_request_time = now
        self.last_request_time = now
        input_tokens = max(int(input_tokens), 0)
        self.input_buffer += input_tokens
        self.request_buffer += 1
        request_type = None
        bucket_tokens = 0
        if self.profile is not None:
            request_type = predict_request_type(
                self.profile, input_tokens, output_length
            )
            key = request_type.key()
            bucket_tokens = int(request_type.input_length) + int(
                request_type.output_bucket
            )
            self.bucket_buffers[key] = (
                self.bucket_buffers.get(key, 0) + bucket_tokens
            )
        return {
            "input_tokens": input_tokens,
            "output_length": int(output_length),
            "bucket_key": None if request_type is None else request_type.key(),
            "bucket_tokens": bucket_tokens,
            "current_input_tokens": self.input_buffer,
        }

    def snapshot(self, now: Optional[float] = None) -> Dict[str, Any]:
        now = time.time() if now is None else float(now)
        self._roll(now)
        return {
            "arrival_window_s": self.window_s,
            "arrival_input_token_rate": self.input_token_rate,
            "arrival_request_rate": self.request_rate,
            "current_window_input_tokens": self.input_buffer,
            "bucket_token_rates": dict(self.bucket_token_rates),
            "last_request_time": self.last_request_time,
            "first_request_time": self.first_request_time,
        }

    def _roll(self, now: float) -> None:
        if self.window_start is None:
            self.window_start = now
            return
        elapsed = now - self.window_start
        if elapsed < self.window_s:
            return
        windows = int(elapsed / self.window_s)
        # Publish the closed window, then drop any fully skipped seconds.
        denom = self.window_s
        self.input_token_rate = self.input_buffer / denom
        self.request_rate = self.request_buffer / denom
        self.bucket_token_rates = {
            key: value / denom for key, value in self.bucket_buffers.items()
        }
        self.input_buffer = 0
        self.request_buffer = 0
        for key in list(self.bucket_buffers):
            self.bucket_buffers[key] = 0
        self.window_start += windows * self.window_s
        if windows > 1:
            self.input_token_rate = 0.0
            self.request_rate = 0.0
            self.bucket_token_rates = {
                key: 0.0 for key in self.bucket_token_rates
            }


class PdMetricsCollector:
    """Sliding-window collector consumed by PD autoscaling hooks."""

    def __init__(self, window_s: float = 10.0, max_records: int = 2048):
        self.window_s = window_s
        self.records: Deque[RequestStageMetrics] = deque(maxlen=max_records)
        self.inflight: Dict[str, RequestStageMetrics] = {}
        self.input_tokens_total = 0
        self.output_tokens_total = 0
        self.completed_requests = 0
        self.arrival_meter = ArrivalTokenMeter()

    def configure_arrival_meter(
        self, profile: Optional[CapacityProfile], window_s: float = 1.0
    ) -> None:
        self.arrival_meter = ArrivalTokenMeter(
            profile=profile, window_s=window_s
        )

    def record_arrival(
        self,
        input_tokens: int,
        output_length: int,
        now: Optional[float] = None,
    ) -> Dict[str, Any]:
        return self.arrival_meter.record_arrival(
            input_tokens, output_length, now=now
        )

    def start_request(
        self,
        request_id: str,
        arrival_time: Optional[float] = None,
        input_tokens: int = 0,
        role_path: str = "monolithic",
    ) -> RequestStageMetrics:
        metrics = RequestStageMetrics(
            request_id=request_id,
            arrival_time=arrival_time or time.time(),
            input_tokens=input_tokens,
            role_path=role_path,
        )
        self.inflight[request_id] = metrics
        return metrics

    def finish_request(
        self,
        request_id: str,
        output_tokens: int = 0,
        input_tokens: Optional[int] = None,
        finish_time: Optional[float] = None,
    ) -> Optional[RequestStageMetrics]:
        metrics = self.inflight.pop(request_id, None)
        if metrics is None:
            return None
        metrics.finish_time = finish_time or time.time()
        metrics.output_tokens = output_tokens
        if input_tokens is not None:
            metrics.input_tokens = input_tokens
        self.records.append(metrics)
        self.input_tokens_total += metrics.input_tokens
        self.output_tokens_total += metrics.output_tokens
        self.completed_requests += 1
        return metrics

    def snapshot(self, now: Optional[float] = None) -> Dict[str, Any]:
        now = now or time.time()
        window_start = now - self.window_s
        recent = [
            record
            for record in self.records
            if (record.finish_time or 0) >= window_start
        ]
        input_tokens = sum(record.input_tokens for record in recent)
        output_tokens = sum(record.output_tokens for record in recent)
        elapsed = self.window_s if self.window_s > 0 else 1.0
        payload = {
            "window_s": self.window_s,
            "completed_requests": self.completed_requests,
            "inflight_requests": len(self.inflight),
            "input_tokens_total": self.input_tokens_total,
            "output_tokens_total": self.output_tokens_total,
            "input_token_rate": input_tokens / elapsed,
            "output_token_rate": output_tokens / elapsed,
            "recent_requests": [record.to_dict() for record in recent[-32:]],
        }
        payload.update(self.arrival_meter.snapshot(now=now))
        return payload

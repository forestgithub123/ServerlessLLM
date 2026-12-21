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


class PdMetricsCollector:
    """Sliding-window collector consumed by PD autoscaling hooks."""

    def __init__(self, window_s: float = 10.0, max_records: int = 2048):
        self.window_s = window_s
        self.records: Deque[RequestStageMetrics] = deque(maxlen=max_records)
        self.inflight: Dict[str, RequestStageMetrics] = {}
        self.input_tokens_total = 0
        self.output_tokens_total = 0
        self.completed_requests = 0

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
        return {
            "window_s": self.window_s,
            "completed_requests": self.completed_requests,
            "inflight_requests": len(self.inflight),
            "input_tokens_total": self.input_tokens_total,
            "output_tokens_total": self.output_tokens_total,
            "input_token_rate": input_tokens / elapsed,
            "output_token_rate": output_tokens / elapsed,
            "recent_requests": [record.to_dict() for record in recent[-32:]],
        }

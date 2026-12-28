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
"""Token Velocity capacity profiles and request bucketing.

The JSON shape follows the official TokenScale profiles: input/output
buckets, a per-bucket decode velocity map, a prefill velocity, and a
convertible-prefill velocity. Numbers are hardware- and model-specific
and must be measured; a profile is never inferred from the model name.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

ProfileSource = Union[str, Mapping[str, Any]]


@dataclass(frozen=True)
class RequestType:
    input_length: int
    input_bucket: int
    output_bucket: int

    def key(self) -> str:
        return bucket_key(self.input_bucket, self.output_bucket)


@dataclass
class CapacityProfile:
    input_buckets: List[int]
    output_buckets: List[int]
    capacity_map: Dict[str, float]
    prefill: float
    convertible_prefill: float
    placeholder: bool = False
    model: str = ""
    hardware: str = ""
    notes: str = ""
    source_path: str = ""

    def bucket_keys(self) -> List[str]:
        return list(self.capacity_map.keys())


def bucket_key(input_bucket: int, output_bucket: int) -> str:
    return f"input{int(input_bucket)}_output{int(output_bucket)}"


def locate_bucket(target: int, buckets: Sequence[int]) -> int:
    """Return the bucket ceiling used by official TokenScale.

    Exact matches stay in that bucket. Otherwise the smallest bucket
    strictly greater than ``target`` is used. Values above every bucket
    fall into the largest bucket.
    """
    if not buckets:
        raise ValueError("bucket list is empty")
    ordered = sorted(int(value) for value in buckets)
    target = int(target)
    for bucket in ordered:
        if bucket >= target:
            return bucket
    return ordered[-1]


def request_output_length(
    request_data: Mapping[str, Any], default: Optional[int] = None
) -> int:
    """Use the request max output length, matching official TokenScale.

    Official code copies ``max_tokens`` into the scaler request. SGLang
    also accepts ``max_new_tokens``. No trained output predictor is used.
    """
    for key in ("max_tokens", "max_new_tokens", "max_completion_tokens"):
        value = request_data.get(key)
        if value is None or value == "":
            continue
        try:
            length = int(value)
        except (TypeError, ValueError):
            continue
        if length > 0:
            return length
    if default is not None and int(default) > 0:
        return int(default)
    return 16


def predict_request_type(
    profile: CapacityProfile, input_length: int, output_length: int
) -> RequestType:
    return RequestType(
        input_length=int(input_length),
        input_bucket=locate_bucket(input_length, profile.input_buckets),
        output_bucket=locate_bucket(output_length, profile.output_buckets),
    )


def obtain_capacity(profile: CapacityProfile, key: str) -> float:
    if key not in profile.capacity_map:
        raise KeyError(f"capacity not found for key: {key}")
    value = float(profile.capacity_map[key])
    if value <= 0:
        raise ValueError(f"capacity for {key} must be positive")
    return value


def load_capacity_profile(source: ProfileSource) -> CapacityProfile:
    if isinstance(source, Mapping):
        payload = dict(source)
        path = ""
    else:
        path = _resolve_profile_path(str(source))
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
    return parse_capacity_profile(payload, source_path=path)


def parse_capacity_profile(
    payload: Mapping[str, Any], source_path: str = ""
) -> CapacityProfile:
    input_buckets = [int(value) for value in payload.get("input_buckets") or []]
    output_buckets = [
        int(value) for value in payload.get("output_buckets") or []
    ]
    raw_map = payload.get("capacity_map") or {}
    capacity_map = {str(key): float(value) for key, value in raw_map.items()}
    if not input_buckets or not output_buckets or not capacity_map:
        raise ValueError(
            "capacity profile needs input_buckets, output_buckets, "
            "and capacity_map"
        )
    prefill = float(payload.get("prefill") or 0)
    convertible_prefill = float(payload.get("convertible_prefill") or 0)
    if prefill <= 0:
        raise ValueError("capacity profile prefill velocity must be positive")
    return CapacityProfile(
        input_buckets=sorted(input_buckets),
        output_buckets=sorted(output_buckets),
        capacity_map=capacity_map,
        prefill=prefill,
        convertible_prefill=convertible_prefill,
        placeholder=bool(payload.get("placeholder", False)),
        model=str(payload.get("model") or ""),
        hardware=str(payload.get("hardware") or ""),
        notes=str(payload.get("notes") or payload.get("_comment") or ""),
        source_path=source_path,
    )


def profile_from_scaling_config(
    auto_scaling_config: Optional[Mapping[str, Any]],
    pd_config: Optional[Mapping[str, Any]] = None,
) -> Optional[CapacityProfile]:
    auto_scaling_config = auto_scaling_config or {}
    pd_config = pd_config or {}
    tokenscale_cfg = dict(pd_config.get("tokenscale") or {})
    source = (
        auto_scaling_config.get("capacity_profile")
        or tokenscale_cfg.get("capacity_profile")
        or pd_config.get("capacity_profile")
    )
    if not source:
        return None
    return load_capacity_profile(source)


def _resolve_profile_path(path: str) -> str:
    if os.path.isabs(path) and os.path.isfile(path):
        return path
    candidates = [
        path,
        os.path.join(os.getcwd(), path),
    ]
    here = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.abspath(os.path.join(here, "..", ".."))
    candidates.append(os.path.join(repo_root, path))
    for candidate in candidates:
        if os.path.isfile(candidate):
            return candidate
    raise FileNotFoundError(f"capacity profile not found: {path}")

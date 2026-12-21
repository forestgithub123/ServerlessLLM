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
from enum import Enum
from typing import Optional, Union


class InstanceRole(str, Enum):
    """Serving role of an inference instance.

    ``CONVERTIBLE`` is reserved for TokenScale convertible decoders: instances
    that normally serve decode and can temporarily accept prefill. The current
    PD runtime launches convertible instances as unified (monolithic) SGLang
    engines so a future TokenScale router can switch them onto the prefill
    path without changing this role vocabulary.
    """

    MONOLITHIC = "monolithic"
    PREFILL = "prefill"
    DECODE = "decode"
    CONVERTIBLE = "convertible"


def parse_instance_role(
    value: Optional[Union[str, InstanceRole]],
    default: InstanceRole = InstanceRole.MONOLITHIC,
) -> InstanceRole:
    if value is None or value == "":
        return default
    if isinstance(value, InstanceRole):
        return value
    normalized = str(value).strip().lower()
    aliases = {
        "null": InstanceRole.MONOLITHIC,
        "none": InstanceRole.MONOLITHIC,
        "unified": InstanceRole.MONOLITHIC,
        "p": InstanceRole.PREFILL,
        "d": InstanceRole.DECODE,
    }
    if normalized in aliases:
        return aliases[normalized]
    try:
        return InstanceRole(normalized)
    except ValueError as exc:
        raise ValueError(f"Unknown instance role: {value}") from exc


def sglang_disaggregation_mode(role: InstanceRole) -> str:
    """Map a ServerlessLLM role onto SGLang ``disaggregation_mode``."""
    if role == InstanceRole.PREFILL:
        return "prefill"
    if role == InstanceRole.DECODE:
        return "decode"
    # Convertible and monolithic instances run a unified engine so they can
    # execute prefill locally when TokenScale later enables conversion.
    return "null"

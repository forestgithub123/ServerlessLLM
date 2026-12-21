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
import random
from typing import Dict, Optional

DEFAULT_BOOTSTRAP_PORT = 8998


def generate_bootstrap_room() -> int:
    """Return a 63-bit rendezvous nonce used by SGLang PD bootstrap."""
    return random.randint(0, 2**63 - 1)


def allocate_bootstrap_port(
    used_ports: set, base_port: int = DEFAULT_BOOTSTRAP_PORT
) -> int:
    port = base_port
    while port in used_ports:
        port += 1
    used_ports.add(port)
    return port


def build_bootstrap_metadata(
    bootstrap_host: str,
    bootstrap_port: int,
    bootstrap_room: Optional[int] = None,
) -> Dict[str, object]:
    return {
        "bootstrap_host": bootstrap_host,
        "bootstrap_port": int(bootstrap_port),
        "bootstrap_room": (
            generate_bootstrap_room()
            if bootstrap_room is None
            else int(bootstrap_room)
        ),
    }

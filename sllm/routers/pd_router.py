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
import asyncio
import time
import uuid
from typing import Dict, Optional

import ray

from sllm.inference_instance import start_instance
from sllm.logger import init_logger
from sllm.pd.autoscaler import pd_auto_scaler, tokenscale_enabled
from sllm.pd.bootstrap import (
    DEFAULT_BOOTSTRAP_PORT,
    allocate_bootstrap_port,
    build_bootstrap_metadata,
)
from sllm.pd.metrics import PdMetricsCollector
from sllm.pd.roles import InstanceRole, parse_instance_role
from sllm.pd.tokenscale import TokenScaleRuntime
from sllm.utils import InstanceHandle

from .roundrobin_router import RoundRobinRouter

logger = init_logger(__name__)

_TOKENSCALE_QUEUE_LIMIT = 1024


class PDRouter(RoundRobinRouter):
    """Prefill-Decode disaggregated router for the SGLang backend.

    Maintains separate prefill, decode, and convertible instance pools and
    coordinates SGLang bootstrap metadata (host/port/room) on every request.
    TokenScale is opt-in through ``auto_scaling_config.policy=token_velocity``.
    """

    def __init__(
        self,
        model_name: str,
        resource_requirements: Dict[str, int],
        backend: str,
        backend_config: Dict,
        router_config: Dict,
        enable_lora: bool = False,
        lora_adapters: Optional[Dict[str, str]] = None,
    ) -> None:
        super().__init__(
            model_name,
            resource_requirements,
            backend,
            backend_config,
            router_config,
            enable_lora,
            lora_adapters,
        )
        self.pd_config = dict(router_config.get("pd_config") or {})
        if not self.pd_config:
            self.pd_config = dict(backend_config.get("pd_config") or {})
        self.metrics = PdMetricsCollector(
            window_s=float(self.pd_config.get("metrics_window_s", 10.0))
        )
        self.prefill_request_count = 0
        self.decode_request_count = 0
        self.convertible_request_count = 0
        self._bootstrap_ports: set = set()
        self._bootstrap_port_base = int(
            self.pd_config.get("bootstrap_port_base", DEFAULT_BOOTSTRAP_PORT)
        )
        self._role_rr_index = {
            InstanceRole.PREFILL: 0,
            InstanceRole.DECODE: 0,
            InstanceRole.CONVERTIBLE: 0,
            InstanceRole.MONOLITHIC: 0,
        }
        initial_scaling = dict(router_config.get("auto_scaling_config") or {})
        self.tokenscale = TokenScaleRuntime(initial_scaling, self.pd_config)
        if self.tokenscale.enabled:
            self.metrics.configure_arrival_meter(self.tokenscale.profile)
        logger.info(
            "Created PD router for model %s config=%s tokenscale=%s",
            model_name,
            self.pd_config,
            self.tokenscale.enabled,
        )

    async def start(
        self, auto_scaling_config: Dict[str, int], mode: str = "inference"
    ):
        self._configure_tokenscale(auto_scaling_config or {})
        await super().start(auto_scaling_config, mode)

    async def update(
        self,
        auto_scaling_config: Optional[Dict[str, int]] = None,
        lora_adapters: Optional[Dict[str, str]] = None,
    ):
        await super().update(auto_scaling_config, lora_adapters)
        if auto_scaling_config is not None:
            self._configure_tokenscale(auto_scaling_config)

    def _configure_tokenscale(self, auto_scaling_config: Dict) -> None:
        self.tokenscale = TokenScaleRuntime(
            auto_scaling_config or {}, self.pd_config
        )
        if self.tokenscale.enabled:
            self.metrics.configure_arrival_meter(self.tokenscale.profile)
            logger.info(
                "TokenScale Token Velocity active for model %s",
                self.model_name,
            )

    def _instances_for_role(
        self, role: InstanceRole, ready_only: bool = True
    ) -> Dict[str, InstanceHandle]:
        pools = (
            self.ready_inference_instances
            if ready_only
            else {
                **self.starting_inference_instances,
                **self.ready_inference_instances,
            }
        )
        return {
            instance_id: handle
            for instance_id, handle in pools.items()
            if parse_instance_role(getattr(handle, "role", None)) == role
        }

    def _count_role(self, role: InstanceRole) -> int:
        ids = set(self.starting_inference_instances) | set(
            self.ready_inference_instances
        )
        count = 0
        for instance_id in ids:
            handle = self.starting_inference_instances.get(
                instance_id
            ) or self.ready_inference_instances.get(instance_id)
            if (
                handle
                and parse_instance_role(getattr(handle, "role", None)) == role
            ):
                count += 1
        return count

    async def _auto_scaler_loop(self):
        while True:
            async with self.auto_scaling_lock:
                auto_scaling_config = self.auto_scaling_config.copy()
            async with self.request_count_lock:
                request_count = self.request_count
            snapshot = self.metrics.snapshot()
            snapshot.update(
                {
                    "request_count": request_count,
                    "prefill_request_count": self.prefill_request_count,
                    "decode_request_count": self.decode_request_count,
                    "convertible_request_count": self.convertible_request_count,
                    "now": time.time(),
                }
            )
            if self.tokenscale.enabled:
                snapshot = self.tokenscale.scaler_metrics(snapshot)
            desired = await pd_auto_scaler(snapshot, auto_scaling_config)
            async with self.instance_management_lock:
                running = {
                    role: self._count_role(role)
                    for role in (
                        InstanceRole.PREFILL,
                        InstanceRole.DECODE,
                        InstanceRole.CONVERTIBLE,
                    )
                }
            if self.tokenscale.enabled:
                logger.info(
                    "TokenScale %s pools running=%s desired=%s "
                    "arrival_tps=%.1f buckets=%s current_window_tokens=%s",
                    self.model_name,
                    running,
                    {
                        "prefill": desired.get("prefill"),
                        "decode": desired.get("decode"),
                        "convertible": desired.get("convertible"),
                    },
                    float(snapshot.get("arrival_input_token_rate", 0.0) or 0.0),
                    snapshot.get("bucket_token_rates"),
                    snapshot.get("current_window_input_tokens"),
                )
            else:
                logger.info(
                    "%s PD pools running=%s desired=%s",
                    self.model_name,
                    running,
                    desired,
                )
            for role in (
                InstanceRole.PREFILL,
                InstanceRole.DECODE,
                InstanceRole.CONVERTIBLE,
            ):
                want = desired.get(role.value, 0)
                have = running.get(role, 0)
                if want > have:
                    await self._create_instance(role=role)
                elif want < have:
                    if (
                        self.tokenscale.enabled
                        and role == InstanceRole.CONVERTIBLE
                    ):
                        logger.info(
                            "TokenScale will not scale down convertible "
                            "instances for model %s",
                            self.model_name,
                        )
                        continue
                    keep_alive = auto_scaling_config.get("keep_alive", 0)
                    if self.idle_time >= keep_alive:
                        stopped = await self._stop_role_instance(role)
                        if stopped:
                            async with self.idle_time_lock:
                                self.idle_time = 0
                    else:
                        async with self.idle_time_lock:
                            self.idle_time += self.loop_interval
            await asyncio.sleep(self.loop_interval)

    async def _create_instance(
        self, role: InstanceRole = InstanceRole.MONOLITHIC
    ):
        instance_id = self._new_instance_id()
        if self.tokenscale.enabled:
            if role == InstanceRole.CONVERTIBLE:
                max_request_length = (
                    self.tokenscale.convert_max_request
                    or _TOKENSCALE_QUEUE_LIMIT
                )
            else:
                max_request_length = _TOKENSCALE_QUEUE_LIMIT
        elif self.auto_scaling_config.get("metric", "") == "concurrency":
            max_request_length = self.auto_scaling_config.get("target", 1)
        else:
            max_request_length = 1
        instance = InstanceHandle(
            instance_id=instance_id,
            max_queue_length=max_request_length,
            num_gpu=self.resource_requirements["num_gpus"],
        )
        instance.role = role.value
        instance.convertible = role == InstanceRole.CONVERTIBLE
        instance.created_at = time.time()
        if role == InstanceRole.PREFILL:
            instance.bootstrap_port = allocate_bootstrap_port(
                self._bootstrap_ports, self._bootstrap_port_base
            )
        async with self.instance_management_lock:
            self.starting_inference_instances[instance_id] = instance
        self.loop.create_task(self._start_instance(instance_id, role=role))
        return instance_id

    def _backend_config_for_role(
        self, role: InstanceRole, instance: InstanceHandle
    ) -> Dict:
        config = dict(self.backend_config)
        config["role"] = role.value
        transfer_backend = self.pd_config.get(
            "transfer_backend",
            config.get("disaggregation_transfer_backend", "mooncake"),
        )
        config["disaggregation_transfer_backend"] = transfer_backend
        if role == InstanceRole.PREFILL:
            config["disaggregation_mode"] = "prefill"
            config["disaggregation_bootstrap_port"] = instance.bootstrap_port
        elif role == InstanceRole.DECODE:
            config["disaggregation_mode"] = "decode"
        else:
            # Convertible and monolithic instances stay unified engines.
            config["disaggregation_mode"] = "null"
        if "pd_config" in self.pd_config:
            pass
        return config

    async def _start_instance(
        self, instance_id, role: InstanceRole = InstanceRole.MONOLITHIC
    ):
        async with self.instance_management_lock:
            if instance_id not in self.starting_inference_instances:
                logger.error(f"Instance {instance_id} not found")
                return
            instance = self.starting_inference_instances[instance_id]
        logger.info(
            "Allocating resources for model %s on instance %s role=%s",
            self.model_name,
            instance_id,
            role.value,
        )
        startup_node = (
            await self.model_loading_scheduler.allocate_resource.remote(
                self.model_name, instance_id, self.resource_requirements
            )
        )
        startup_config = {
            "num_cpus": self.resource_requirements["num_cpus"],
            "num_gpus": self.resource_requirements["num_gpus"],
            "resources": {
                "worker_node": 0.1,
                f"worker_id_{startup_node}": 0.1,
            },
        }
        backend_config = self._backend_config_for_role(role, instance)
        await start_instance.options(
            resources={
                "worker_node": 0.1,
                f"worker_id_{startup_node}": 0.1,
            }
        ).remote(
            instance_id,
            self.backend,
            self.model_name,
            backend_config,
            startup_config,
        )
        instance.backend_instance = ray.get_actor(instance_id)
        async with instance.lock:
            instance.ready = True
            instance.node_id = startup_node
        await instance.backend_instance.init_backend.remote()
        try:
            status = await instance.backend_instance.get_status.remote()
            instance.bootstrap_host = status.get("bootstrap_host")
            if status.get("bootstrap_port"):
                instance.bootstrap_port = status.get("bootstrap_port")
        except Exception:
            logger.info(
                "Backend %s does not expose get_status; using router defaults",
                instance_id,
            )

        async with self.instance_management_lock:
            self.ready_inference_instances[instance_id] = instance
            self.starting_inference_instances.pop(instance_id)
        return instance_id

    async def _stop_role_instance(self, role: InstanceRole) -> bool:
        async with self.instance_management_lock:
            candidates = [
                (instance_id, handle)
                for instance_id, handle in self.ready_inference_instances.items()
                if parse_instance_role(getattr(handle, "role", None)) == role
            ]
        if not candidates:
            return False
        now = time.time()
        min_life = (
            self.tokenscale.min_life_time if self.tokenscale.enabled else 0.0
        )
        for instance_id, handle in reversed(candidates):
            if self.tokenscale.enabled and (
                role == InstanceRole.CONVERTIBLE
                or getattr(handle, "convertible", False)
            ):
                logger.info(
                    "Skip stopping convertible instance %s", instance_id
                )
                continue
            created_at = getattr(handle, "created_at", None)
            if (
                min_life > 0
                and created_at is not None
                and (now - created_at) < min_life
            ):
                logger.info(
                    "Skip stopping instance %s; lifetime %.1fs < min %.1fs",
                    instance_id,
                    now - created_at,
                    min_life,
                )
                continue
            async with handle.lock:
                inflight = handle.concurrency
            if inflight > 0:
                logger.info(
                    "Skip stopping instance %s; %s in-flight requests",
                    instance_id,
                    inflight,
                )
                continue
            await self._stop_instance(instance_id)
            return True
        logger.info(
            "No idle %s instance available to stop for model %s",
            role.value,
            self.model_name,
        )
        return False

    async def _pick_ready_instance(
        self, role: InstanceRole
    ) -> Optional[InstanceHandle]:
        while True:
            async with self.running_lock:
                if not self.running:
                    return None
            async with self.instance_management_lock:
                options = list(self._instances_for_role(role).items())
            if not options:
                await asyncio.sleep(self.loop_interval)
                continue
            if (
                self.tokenscale.enabled
                and role == InstanceRole.PREFILL
                and options
            ):
                options = sorted(
                    options,
                    key=lambda item: getattr(item[1], "inflight_tokens", 0),
                )
                instance_id, instance = options[0]
            else:
                index = self._role_rr_index[role] % len(options)
                self._role_rr_index[role] += 1
                instance_id, instance = options[index]
            async with self.instance_management_lock:
                if instance_id not in self.ready_inference_instances:
                    continue
                if await instance.check_request_queue():
                    allocated = await instance.add_requests(1)
                    if allocated:
                        return instance
            await asyncio.sleep(self.loop_interval)

    async def _try_pick_convertible(self) -> Optional[InstanceHandle]:
        async with self.instance_management_lock:
            options = list(
                self._instances_for_role(InstanceRole.CONVERTIBLE).items()
            )
        for instance_id, instance in options:
            async with self.instance_management_lock:
                if instance_id not in self.ready_inference_instances:
                    continue
                if await instance.check_request_queue():
                    allocated = await instance.add_requests(1)
                    if allocated:
                        return instance
        return None

    def select_pd_pair(
        self,
        prefill: InstanceHandle,
        decode: InstanceHandle,
        convertible: Optional[InstanceHandle] = None,
    ):
        """Hook for TokenScale pair selection.

        Default policy uses the instances already chosen by round-robin.
        Convertible routing is decided in ``inference`` when TokenScale is
        enabled; this hook stays available for tests and later policies.
        """
        return prefill, decode, convertible

    async def inference(self, request_data: dict, action: str):
        async with self.running_lock:
            if not self.running:
                return {"error": "Instance stopped"}

        if action != "generate":
            return await super().inference(request_data, action)

        request_id = (
            request_data.get("request_id") or f"chatcmpl-{uuid.uuid4()}"
        )
        request_data = dict(request_data)
        request_data["request_id"] = request_id
        arrival = time.time()
        input_tokens = _estimate_input_tokens(request_data)
        output_length = self.tokenscale.output_length(request_data)
        arrival_info = {}
        if self.tokenscale.enabled:
            arrival_info = self.metrics.record_arrival(
                input_tokens, output_length, now=arrival
            )
        stage = self.metrics.start_request(
            request_id,
            arrival_time=arrival,
            input_tokens=input_tokens,
            role_path="pd",
        )

        async with self.request_count_lock:
            self.request_count += 1
        async with self.idle_time_lock:
            self.idle_time = 0

        if self.tokenscale.enabled:
            convertible_result = await self._maybe_route_convertible(
                request_data, stage, arrival, arrival_info
            )
            if convertible_result is not None:
                return convertible_result

        prefill = await self._pick_ready_instance(InstanceRole.PREFILL)
        decode = await self._pick_ready_instance(InstanceRole.DECODE)
        convertible_pool = self._instances_for_role(InstanceRole.CONVERTIBLE)
        convertible = next(iter(convertible_pool.values()), None)
        if prefill is None or decode is None:
            await self._release_pd_request(prefill, decode)
            return {"error": "PD router stopped before instances were ready"}

        prefill, decode, convertible = self.select_pd_pair(
            prefill, decode, convertible
        )
        if self.tokenscale.enabled:
            prefill.inflight_tokens += input_tokens
        bootstrap_host = getattr(prefill, "bootstrap_host", None) or "127.0.0.1"
        bootstrap_port = getattr(prefill, "bootstrap_port", None) or int(
            self.pd_config.get("bootstrap_port_base", DEFAULT_BOOTSTRAP_PORT)
        )
        bootstrap = build_bootstrap_metadata(bootstrap_host, bootstrap_port)
        prefill_req = dict(request_data)
        decode_req = dict(request_data)
        prefill_req.update(bootstrap)
        decode_req.update(bootstrap)
        prefill_req["pd_stage"] = "prefill"
        decode_req["pd_stage"] = "decode"

        stage.prefill_instance_id = prefill.instance_id
        stage.decode_instance_id = decode.instance_id
        stage.prefill_start = time.time()
        stage.decode_start = stage.prefill_start
        stage.kv_transfer_start = stage.prefill_start
        self.prefill_request_count += 1
        self.decode_request_count += 1

        try:
            prefill_task = prefill.backend_instance.generate.remote(
                request_data=prefill_req
            )
            decode_result = await decode.backend_instance.generate.remote(
                request_data=decode_req
            )
            prefill_result = await prefill_task
        except Exception as exc:
            logger.error("PD generate failed: %s", exc)
            decode_result = {"error": f"PD generate failed: {exc}"}
            prefill_result = decode_result
        finally:
            stage.prefill_end = time.time()
            stage.kv_transfer_end = stage.prefill_end
            stage.decode_end = stage.prefill_end
            self.prefill_request_count = max(0, self.prefill_request_count - 1)
            self.decode_request_count = max(0, self.decode_request_count - 1)
            if self.tokenscale.enabled:
                prefill.inflight_tokens = max(
                    0, prefill.inflight_tokens - input_tokens
                )
            await prefill.add_requests(-1)
            await decode.add_requests(-1)
            async with self.request_count_lock:
                self.request_count -= 1

        usage = {}
        if isinstance(decode_result, dict):
            usage = decode_result.get("usage") or {}
        finished = self.metrics.finish_request(
            request_id,
            output_tokens=int(usage.get("completion_tokens", 0) or 0),
            input_tokens=int(
                usage.get("prompt_tokens", input_tokens) or input_tokens
            ),
        )
        if isinstance(decode_result, dict) and finished is not None:
            decode_result.setdefault("sllm_metrics", {}).update(
                finished.to_dict()
            )
            decode_result["sllm_metrics"]["prefill_result"] = (
                prefill_result.get("sllm_metrics")
                if isinstance(prefill_result, dict)
                else None
            )
            decode_result["sllm_metrics"]["tokenscale"] = {
                "enabled": self.tokenscale.enabled,
                "path": "pd",
            }
        return decode_result

    async def _maybe_route_convertible(
        self,
        request_data: dict,
        stage,
        arrival: float,
        arrival_info: dict,
    ):
        snapshot = self.metrics.arrival_meter.snapshot(now=arrival)
        snapshot["current_window_input_tokens"] = arrival_info.get(
            "current_input_tokens",
            snapshot.get("current_window_input_tokens", 0),
        )
        prefill_n = self._count_role(InstanceRole.PREFILL)
        convertible_n = self._count_role(InstanceRole.CONVERTIBLE)
        burst = self.tokenscale.burst_state(
            snapshot, prefill_n, convertible_n, arrival
        )
        convertible = None
        if burst.get("prefill_capacity_exceed") and burst.get("warmup_ready"):
            convertible = await self._try_pick_convertible()
        decision = self.tokenscale.route_decision(
            burst, convertible_available=convertible is not None
        )
        logger.info(
            "TokenScale route request=%s exceed=%s warmup=%s "
            "window_tokens=%s decision=%s convertible=%s",
            request_data.get("request_id"),
            burst.get("prefill_capacity_exceed"),
            burst.get("warmup_ready"),
            burst.get("current_window_input_tokens"),
            decision.reason,
            None if convertible is None else convertible.instance_id,
        )
        if not decision.skip_prefill or convertible is None:
            if convertible is not None:
                await convertible.add_requests(-1)
            return None
        return await self._run_convertible_request(
            request_data, stage, convertible, burst, decision
        )

    async def _run_convertible_request(
        self,
        request_data: dict,
        stage,
        convertible: InstanceHandle,
        burst: dict,
        decision,
    ):
        # Send the original request. Convertible engines are unified SGLang
        # instances, so they must prefill and decode locally without PD
        # bootstrap metadata.
        convertible_req = dict(request_data)
        convertible_req["pd_stage"] = "convertible"
        stage.role_path = "convertible"
        stage.decode_instance_id = convertible.instance_id
        stage.prefill_instance_id = convertible.instance_id
        stage.prefill_start = time.time()
        stage.decode_start = stage.prefill_start
        self.convertible_request_count += 1
        logger.info(
            "TokenScale convertible routing request=%s instance=%s "
            "skip_prefill=true",
            request_data.get("request_id"),
            convertible.instance_id,
        )
        try:
            result = await convertible.backend_instance.generate.remote(
                request_data=convertible_req
            )
        except Exception as exc:
            logger.error("TokenScale convertible generate failed: %s", exc)
            result = {"error": f"Convertible generate failed: {exc}"}
        finally:
            stage.prefill_end = time.time()
            stage.decode_end = stage.prefill_end
            self.convertible_request_count = max(
                0, self.convertible_request_count - 1
            )
            await convertible.add_requests(-1)
            async with self.request_count_lock:
                self.request_count -= 1

        usage = {}
        if isinstance(result, dict):
            usage = result.get("usage") or {}
        finished = self.metrics.finish_request(
            stage.request_id,
            output_tokens=int(usage.get("completion_tokens", 0) or 0),
            input_tokens=int(
                usage.get("prompt_tokens", stage.input_tokens)
                or stage.input_tokens
            ),
        )
        if isinstance(result, dict) and finished is not None:
            result.setdefault("sllm_metrics", {}).update(finished.to_dict())
            result["sllm_metrics"]["tokenscale"] = {
                "enabled": True,
                "path": "convertible",
                "skip_prefill": True,
                "reason": decision.reason,
                "burst": burst,
            }
        return result

    async def _release_pd_request(self, prefill, decode):
        if prefill is not None:
            await prefill.add_requests(-1)
        if decode is not None:
            await decode.add_requests(-1)
        async with self.request_count_lock:
            self.request_count = max(0, self.request_count - 1)

    async def get_pd_metrics(self) -> Dict:
        snapshot = self.metrics.snapshot()
        snapshot["request_count"] = self.request_count
        snapshot["prefill_request_count"] = self.prefill_request_count
        snapshot["decode_request_count"] = self.decode_request_count
        snapshot["convertible_request_count"] = self.convertible_request_count
        async with self.instance_management_lock:
            snapshot["pools"] = {
                role.value: list(self._instances_for_role(role).keys())
                for role in InstanceRole
            }
        snapshot["tokenscale"] = {
            "enabled": self.tokenscale.enabled,
            "convert_instance": self.tokenscale.convert_instance,
            "convert_max_request": self.tokenscale.convert_max_request,
            "warmup_s": self.tokenscale.warmup_s,
            "profile_placeholder": (
                None
                if self.tokenscale.profile is None
                else self.tokenscale.profile.placeholder
            ),
            "prefill_velocity": (
                None
                if self.tokenscale.profile is None
                else self.tokenscale.profile.prefill
            ),
        }
        return snapshot

    async def get_autoscaling_metrics(self) -> Dict:
        """TokenScale hook: current scaler inputs."""
        return await self.get_pd_metrics()


def _estimate_input_tokens(request_data: dict) -> int:
    if request_data.get("input_tokens"):
        return len(request_data["input_tokens"])
    prompt = request_data.get("prompt")
    if not prompt:
        messages = request_data.get("messages") or []
        prompt = " ".join(
            str(message.get("content", ""))
            for message in messages
            if isinstance(message, dict)
        )
    if not prompt:
        return 0
    return max(1, len(str(prompt).split()))

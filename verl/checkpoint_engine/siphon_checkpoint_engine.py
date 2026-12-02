"""``CheckpointEngine`` backend registered as ``siphon``.

The sync is driven by :class:`SiphonCheckpointEngineManager` through
``siphon.session.Session``; trainer and rollout ranks are reached by their
``siphon_call`` methods. This class only satisfies verl's registry so
``backend=siphon`` resolves; it moves no weights itself.
"""

from __future__ import annotations

import logging
import os
import socket
from typing import Any, Generator

import torch

from verl.checkpoint_engine.base import CheckpointEngine, CheckpointEngineRegistry

logger = logging.getLogger(__name__)


@CheckpointEngineRegistry.register("siphon")
class SiphonCheckpointEngine(CheckpointEngine):
    """Pull-based MORI sync: trainer publishes, rollout sinks read the plan."""

    # Trainer prepare() is independent of the sink sync; the manager waits on
    # both sides explicitly (same shape as a publish/commit backend).
    support_publish_weights = True
    wire_format = "named_tensors"

    def __init__(
        self,
        bucket_size: int = 0,
        is_master: bool = False,
        plan: str = "auto",
        plan_cache_dir: str = "~/.cache/siphon/plans",
        window: int = 2,
        num_streams: int = 64,
        strided: bool = True,
        startup_check: bool = True,
        verify: bool = False,
        **_ignored,
    ) -> None:
        self.bucket_size = int(bucket_size)
        self.is_master = bool(is_master)
        self.plan = plan
        self.plan_cache_dir = os.path.expanduser(plan_cache_dir)
        self.window = int(window)
        self.num_streams = int(num_streams)
        self.strided = bool(strided)
        self.startup_check = bool(startup_check)
        self.verify = bool(verify)
        self._role = "unknown"

    def prepare(self) -> dict[str, Any]:
        return {
            "role": self._role,
            "host": socket.gethostbyname(socket.gethostname()),
            "pid": os.getpid(),
        }

    @classmethod
    def build_topology(
        cls, actor_wg_world_size: int, rollout_world_size: int, metadata: list[dict]
    ) -> tuple[dict[str, list[Any]], dict[str, list[Any]]]:
        # Manager drives init; topology is a no-op passthrough of ranks.
        n = actor_wg_world_size + rollout_world_size
        empty = {
            "rank": list(range(actor_wg_world_size)),
            "world_size": [n] * actor_wg_world_size,
            "side": ["actor"] * actor_wg_world_size,
        }
        rollout = {
            "rank": list(range(rollout_world_size)),
            "world_size": [n] * rollout_world_size,
            "side": ["rollout"] * rollout_world_size,
        }
        return empty, rollout

    def init_process_group(self, **kwargs):
        self._role = str(kwargs.get("side", self._role))

    def finalize(self):
        return None

    async def send_weights(
        self,
        weights: Generator[tuple[str, torch.Tensor], None, None] | Any,
        global_steps: int | None = None,
    ):
        # siphon reads the resident trainer tensors by plan; nothing is streamed.
        return {"siphon/prepared": 0.0}

    async def receive_weights(
        self,
        global_steps: int | None = None,
    ) -> Generator[tuple[str, torch.Tensor], None, None]:
        # Sinks sync in-place via the vLLM worker extension; nothing to yield.
        if False:  # pragma: no cover — keep this a generator
            yield "", torch.empty(0)
        return

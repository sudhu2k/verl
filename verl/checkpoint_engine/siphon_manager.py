"""verl ``CheckpointEngineManager`` over :class:`siphon.session.Session`.

verl-specific here: config mapping, the dispatcher over verl's RPC, and the
lifecycle around a sync (abort and resume generation, KV cache, weight version).
"""

from __future__ import annotations

import asyncio
import logging
import os

from verl.checkpoint_engine.base import CheckpointEngineManager
from verl.utils.ray_utils import auto_await

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))


class _VerlDispatcher:
    """Trainer calls go to the actor worker group's ``siphon_call``; rollout calls to
    every vLLM worker through each replica server's ``collective_rpc``."""

    def __init__(self, actor_wg, replicas) -> None:
        self.actor_wg = actor_wg
        self.servers = [getattr(r, "server_handle", None) for r in replicas]
        if any(s is None for s in self.servers):
            raise RuntimeError("siphon needs replica.server_handle for collective_rpc")

    async def trainers(self, fn: str, **kw) -> list:
        # Bound worker-group method: colocated workers prefix registered methods
        # with their role, so execute_all_async("siphon_call") can't find them.
        return await asyncio.to_thread(self.actor_wg.siphon_call, fn, kw)

    async def rollouts(self, fn: str, per_replica: list[dict]) -> list:
        return list(await asyncio.gather(*[
            s.collective_rpc.remote("siphon_call", kwargs={"fn": fn, "kw": kw})
            for s, kw in zip(self.servers, per_replica)
        ]))


class SiphonCheckpointEngineManager(CheckpointEngineManager):
    """Trainer ranks serve their live weights; vLLM workers pull them (no HF streaming).

    ``engine_kwargs.siphon`` keys: ``plan`` (path or ``auto``), ``plan_cache_dir``,
    ``window``, ``num_streams``, ``strided``, ``startup_check``, ``verify``; with
    ``plan=auto`` also ``model_dir``, ``trainer_engine_config``,
    ``vllm_engine_kwargs``, optionally ``n_trainer``, ``n_vllm``, ``device``.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._siphon_kw = dict(self.config.engine_kwargs.get("siphon") or {})
        self._session = None
        self._version = 0
        # vLLM sleep mode (cumem) moves the weights siphon registered.
        if any(getattr(r.config, "enable_sleep_mode", False) for r in self.replicas):
            self.close()
            raise ValueError(
                "checkpoint_engine.backend=siphon needs "
                "actor_rollout_ref.rollout.enable_sleep_mode=False"
            )

    def _cfg(self, key: str, default=None):
        return self._siphon_kw.get(key, default)

    async def _init_session(self, check: bool) -> None:
        from siphon.session import Session, SiphonCheckError, resolve_plan

        trainer_cfg, vllm_kwargs = self._cfg("trainer_engine_config"), self._cfg("vllm_engine_kwargs")
        plan_path = resolve_plan(
            plan=str(self._cfg("plan", "auto") or "auto"),
            plan_cache_dir=str(self._cfg("plan_cache_dir", "~/.cache/siphon/plans")),
            model_dir=self._cfg("model_dir"),
            trainer=("megatron", dict(trainer_cfg)) if trainer_cfg else None,
            rollout=("vllm", dict(vllm_kwargs)) if vllm_kwargs else None,
            n_trainer=int(self._cfg("n_trainer") or self.actor_wg.world_size),
            n_vllm=int(self._cfg("n_vllm") or len(self.replicas)),
            device=str(self._cfg("device", "auto")),
        )
        session = Session(
            _VerlDispatcher(self.actor_wg, self.replicas), len(self.replicas),
            plan_path=plan_path, window=int(self._cfg("window", 0)),
            num_streams=int(self._cfg("num_streams", 64)),
            strided=bool(self._cfg("strided", True)),
        )
        try:
            info = await session.init(check=check)
        except SiphonCheckError as e:
            raise SiphonCheckError(
                f"{e} (the check needs vLLM to load the checkpoint: rollout.load_format=auto, "
                "not dummy; or set siphon.startup_check=false)") from None
        self._session = session
        print(f"siphon weight sync ready in {info['ready_s']:.2f}s: {info['n_src']} trainer "
              f"ranks, {info['n_dst']} rollout ranks over {'+'.join(info['transports'])}, "
              f"plan {plan_path}", flush=True)
        if check:
            print(f"siphon startup check passed ({info['check_s']:.3f}s)", flush=True)

    @auto_await
    async def update_weights(self, global_steps: int = None):
        # Siphon writes into the live vLLM parameters, so generation must be
        # stopped for the duration of the reads.
        await self.abort_replicas()
        try:
            if self._session is None:
                await self._init_session(bool(self._cfg("startup_check", True)) and not global_steps)
            self._version = int(global_steps) if global_steps is not None else self._version + 1
            stats = await self._session.sync(self._version, verify=bool(self._cfg("verify", False)))
            # As verl's own sync: cached prefixes were computed with the old
            # weights, and new samples are tagged with this weight version.
            servers = [s for r in self.replicas for s in (r.servers or [r.server_handle])]
            await asyncio.gather(*[s.clear_kv_cache.remote() for s in servers])
            await asyncio.gather(*[s.set_global_steps.remote(self._version) for s in servers])
            return {
                "timing/weight_sync_siphon_s": stats["sync_s"],
                "timing/weight_sync_siphon_transfer_s": stats["transfer_s"],
                "weight_sync/backend_siphon": 1.0,
            }
        finally:
            await self.resume_generation_replicas()

"""verl's vLLM worker extension plus siphon's rollout ``siphon_call``.

Selected by ``vLLMHttpServer._get_worker_extension_cls`` when
``checkpoint_engine.backend=siphon``.
"""

from __future__ import annotations

from siphon.adapters.rollouts.vllm.worker import SiphonVllmWorkerMixin

try:
    from verl.workers.rollout.vllm_rollout.utils import vLLMColocateWorkerExtension

    class SiphonColocateWorkerExtension(SiphonVllmWorkerMixin, vLLMColocateWorkerExtension):
        """verl's colocate extension plus ``siphon_call``."""

except ImportError:  # pragma: no cover — verl not on path at doc build time
    SiphonColocateWorkerExtension = SiphonVllmWorkerMixin  # type: ignore[misc, assignment]

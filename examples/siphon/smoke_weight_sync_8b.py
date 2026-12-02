#!/usr/bin/env python3
"""One-node siphon weight-sync smoke for verl's integration surface.

Builds (or loads) an 8B TP1 plan, registers a Megatron ``WeightSource`` and a
vLLM ``WeightSink`` through the same APIs the GRPO path uses, runs a startup
check sync, and prints transfer time.

Usage (inside the Lumen/MORI image, with the verl-siphon venv)::

    source /home/sugovind/venvs/verl-siphon/bin/activate
    export PYTHONPATH=/home/sugovind/rocm-siphon:/home/sugovind/verl
    HIP_VISIBLE_DEVICES=0,1 python examples/siphon/smoke_weight_sync_8b.py
"""

from __future__ import annotations

import json
import os
import socket
import time

import torch


def main() -> None:
    import verl.checkpoint_engine  # noqa: F401 — registers the siphon backend

    from siphon.adapters.trainers.megatron.adapter import MegatronRuntimeSide
    from siphon.adapters.rollouts.vllm import VllmRuntimeSide, VllmAdapter
    from siphon.api import WeightSource, WeightSink
    from siphon.build.builder import build_plan
    from siphon.probe.weight_source_map import mori_source_tensors
    from siphon.transport.mori.weight_transfer import compare_hashes, with_shards
    from siphon.plan.weight_plan import Plan

    model = os.environ.get("MODEL_PATH", "/data/rl_data/models/Qwen3-8B-Base")
    cache = os.environ.get(
        "SIPHON_PLAN_CACHE",
        "/data/rl_data/logs/ipc-atom/moribench/siphon-plans/cache",
    )
    trainer_cfg = {
        "tensor_model_parallel_size": 1,
        "pipeline_model_parallel_size": 1,
        "context_parallel_size": 1,
        "expert_model_parallel_size": 1,
        "sequence_parallel": False,
        "data_parallel": "ddp",
        "seed": 42,
        "build_optimizer": False,
    }
    vllm_kwargs = {"tensor_parallel_size": 1, "dtype": "bfloat16"}

    print("[smoke] build/load plan", flush=True)
    result = build_plan(
        model_dir=model,
        trainer=("megatron", trainer_cfg),
        rollout=("vllm", vllm_kwargs),
        n_trainer=1,
        n_vllm=1,
        cache_dir=cache,
        device="cuda",
    )
    plan_path = result["plan"]
    print(json.dumps({k: result[k] for k in ("plan", "key", "cached")}, indent=2), flush=True)

    # --- trainer side on GPU 0 ---
    print("[smoke] build megatron trainer on cuda:0", flush=True)
    os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("HIP_VISIBLE_DEVICES", "0,1").split(",")[0]
    # Re-enter with single visible device for the trainer process portion: use device 0 of current view.
    torch.cuda.set_device(0)
    from siphon.adapters.trainers.megatron.build import MegatronModelBuilder
    from siphon.adapters.trainers.megatron.bridges.core import load_hf_safetensors

    # Offline builder path already validated maps; for live sync we need a real module.
    # Use siphon's MegatronModelBuilder under a 1-rank torch.distributed group.
    import torch.distributed as dist

    if not dist.is_initialized():
        dist.init_process_group(backend="gloo", rank=0, world_size=1,
                                init_method="tcp://127.0.0.1:29599")
    builder = MegatronModelBuilder(model, trainer_cfg)
    # Parallel state: MegatronModelBuilder expects mcore parallel already inited by torchrun
    # in production. For this smoke, use the probe maps + Cpu path? Prefer GPU module.
    try:
        from megatron.core import parallel_state as mpu
        if not mpu.model_parallel_is_initialized():
            mpu.initialize_model_parallel(
                tensor_model_parallel_size=1,
                pipeline_model_parallel_size=1,
                context_parallel_size=1,
                expert_model_parallel_size=1,
            )
        module = builder.build_model()
        hf = load_hf_safetensors(model)
        missing = module.load_state_dict(builder.hf_state_for_rank(module, hf), strict=False)
        bad = [k for k in missing.missing_keys if "_extra_state" not in k]
        if bad:
            raise RuntimeError(f"missing keys: {bad[:5]}")
        tensors = dict(mori_source_tensors(module))
    except Exception as e:
        print(f"[smoke] megatron live build failed ({e!r}); falling back to plan-only verify skip",
              flush=True)
        raise

    plan = Plan.load(plan_path)
    host = socket.gethostbyname(socket.gethostname())
    side = MegatronRuntimeSide(module, trainer_cfg, 0, 0, host=host, n_trainer=1)
    # Override tensors via WeightSource from side
    src = WeightSource(side, plan, 0, num_streams=32)
    export = src.export().to_wire()
    print(f"[smoke] source: {len(src.raw.params)} params, {len(src.raw.memories)} regs", flush=True)

    # --- vLLM side on GPU 1 ---
    print("[smoke] load vLLM on cuda:1 via CpuVllm GPU path", flush=True)
    # Build rollout weights with the adapter probe (GPU), then WeightSink.
    adapter = VllmAdapter()
    rkey = {"tp": 1, "pp": 1, "dp": 1, "pcp": 1, "dcp": 1,
            "expert_parallel": False, "engine_args": {"dtype": "bfloat16"},
            "model": os.path.abspath(model)}
    # Use a second device if available
    n = torch.cuda.device_count()
    if n < 1:
        raise RuntimeError("need a GPU")
    # Same process: put vLLM params on device 0 for XGMI/local test when only trainer+vllm share
    # For true 2-GPU, run this script under torchrun; here we sync on one GPU for registration smoke.
    vside = adapter.build_side(rkey, rank=0, device="cuda")
    vside.load_hf(model)
    params = dict(vside.write_targets())
    # Move to CUDA if CPU
    params = {k: (v if v.is_cuda else v.to("cuda:0")) for k, v in params.items()}
    rside = VllmRuntimeSide(params, 0, 0, host=host, key=rkey)
    plan2 = with_shards(plan, [export])
    sink = WeightSink(
        rside, [export], plan=plan2, node=False,
        startup_check=False, window=2, num_streams=32, strided=True,
    )
    sink.prepare()
    print(f"[smoke] sink ready: {sink.raw.bytes/1e9:.2f} GB", flush=True)

    src.raw.prepare()
    before = sink.raw.hashes()
    bad = compare_hashes(plan2, 0, before, [src.raw.hashes()])
    if bad:
        print("[smoke] pre-sync hash diffs (expected if random init):", bad[:3], flush=True)

    t0 = time.perf_counter()
    stats = sink.sync(1)
    dt = time.perf_counter() - t0
    after = sink.raw.hashes()
    bad2 = compare_hashes(plan2, 0, after, [src.raw.hashes()])
    print(json.dumps({
        "transfer_s": stats.transfer_s,
        "wall_s": dt,
        "bytes": stats.bytes,
        "startup_hash_mismatches": len(bad2),
        "mismatches": bad2[:3],
        "ok": len(bad2) == 0,
    }, indent=2), flush=True)
    if bad2:
        raise SystemExit(1)
    print("[smoke] PASS", flush=True)


if __name__ == "__main__":
    main()

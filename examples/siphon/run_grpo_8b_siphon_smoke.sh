#!/usr/bin/env bash
# GRPO smoke for checkpoint_engine.backend=siphon (BACKEND=nccl for the verl baseline).
# siphon needs dedicated rollout GPUs: trainer.v1.trainer_mode=separate_async,
# Megatron trainer on N_TRAIN GPUs + standalone vLLM replicas on N_ROLLOUT GPUs.
# Layout: TTP/TPP/TEP (trainer TP/PP/EP, expert TP 1), VTP (vLLM TP), VEP=1 (vLLM EP = VTP).
# WINDOW=<n> sets siphon window; FSDP=1 trains with Megatron-FSDP.
# Cross-node: TRAIN_NODES/ROLLOUT_NODES with N_TRAIN/N_ROLLOUT GPUs per node, and
# RAY_ADDRESS=auto to join a running cluster.
set -xeuo pipefail
VERL_DIR=${VERL_DIR:-/home/sugovind/verl}
SIPHON_SRC=${SIPHON_SRC:-/home/sugovind/rocm-siphon}
# VENV=<path> activates a venv; containers with the deps preinstalled leave it unset.
VENV=${VENV-/home/sugovind/venvs/verl-siphon}
[ -n "$VENV" ] && [ -f "$VENV/bin/activate" ] && source "$VENV/bin/activate"
# Extend PYTHONPATH, never replace it: the image's value carries amd_smi, which vLLM needs on ROCm.
export PYTHONPATH=$SIPHON_SRC:$VERL_DIR${EXTRA_PYTHONPATH:+:$EXTRA_PYTHONPATH}${PYTHONPATH:+:$PYTHONPATH}
# siphon registers weights through MORI IPC handles: no expandable segments in any process.
export PYTORCH_CUDA_ALLOC_CONF= HSA_DISABLE_FRAGMENT_ALLOCATOR=
export CUDA_DEVICE_MAX_CONNECTIONS=1
export VLLM_ROCM_USE_AITER=0
export VLLM_USE_V1=1
export VERL_USE_UV=0
export WANDB_MODE=disabled
export HYDRA_FULL_ERROR=1
# Ray on AMD takes its GPU ids from HIP_VISIBLE_DEVICES; with only CUDA set it
# sees every GPU on the node. Select GPUs through HIP and leave CUDA unset.
export HIP_VISIBLE_DEVICES=${GPUS:-4,5,6,7}
unset CUDA_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES || true
MODEL_PATH=${MODEL_PATH:-/data/rl_data/models/Qwen3-8B-Base}
DATA_DIR=${DATA_DIR:-/data/rl_data/verl_data/gsm8k}
PLAN_CACHE=${PLAN_CACHE:-/data/rl_data/logs/ipc-atom/moribench/siphon-plans/cache}
LOGDIR=${LOGDIR:-/data/rl_data/logs/siphon-verl}
N_TRAIN=${N_TRAIN:-2}
N_ROLLOUT=${N_ROLLOUT:-2}
TRAIN_NODES=${TRAIN_NODES:-1}
ROLLOUT_NODES=${ROLLOUT_NODES:-1}
TTP=${TTP:-1} TPP=${TPP:-1} TEP=${TEP:-1}
VTP=${VTP:-1} VEP=${VEP:-0}
[ "$VEP" = 1 ] && VEPS=$VTP || VEPS=1
PARAMETER_SYNC_STEP=${PARAMETER_SYNC_STEP:-2}
PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-4}
STEPS=${STEPS:-3}
# weight_sync window: stage-2 (XGMI) rounds in flight per rollout rank; <= 0 is no cap.
WINDOW=${WINDOW:-0}
# FSDP=1: Megatron-FSDP trainer (siphon registers the resident weight shards).
FSDP=${FSDP:-0}
FSDP_ARGS=(); DATA_PARALLEL=ddp
[ "$FSDP" = 1 ] && { FSDP_ARGS=(actor_rollout_ref.actor.megatron.use_megatron_fsdp=True); DATA_PARALLEL=megatron_fsdp; }
BACKEND=${BACKEND:-siphon}  # siphon | nccl
RUN_NAME=${RUN_NAME:-grpo_8b_${BACKEND}_t${N_TRAIN}_r${N_ROLLOUT}}
MOE_ARGS=()
[ "$TEP" -gt 1 ] && MOE_ARGS=(+actor_rollout_ref.actor.megatron.override_transformer_config.moe_grouped_gemm=True)
# As in the Lumen-RL runs: vLLM's custom all-reduce has faulted on ROCm with TP > 1.
VLLM_ARGS=()
[ "$VTP" -gt 1 ] && VLLM_ARGS=(+actor_rollout_ref.rollout.engine_kwargs.vllm.disable_custom_all_reduce=True)
# Fixed micro-batches (default): every rank runs the same number of them. DYNAMIC_BSZ=True can
# leave expert-parallel ranks with different counts, which deadlocks the MoE all-to-all.
BSZ_ARGS=()
[ "${DYNAMIC_BSZ:-False}" = False ] && BSZ_ARGS=(actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1)
mkdir -p "$LOGDIR" "$PLAN_CACHE"

SIPHON=+actor_rollout_ref.rollout.checkpoint_engine.engine_kwargs.siphon
if [ "$BACKEND" = siphon ]; then
  SYNC_ARGS=(
    ++actor_rollout_ref.rollout.checkpoint_manager_class=verl.checkpoint_engine.siphon_manager.SiphonCheckpointEngineManager
    actor_rollout_ref.rollout.checkpoint_engine.backend=siphon
    $SIPHON.window=$WINDOW
    $SIPHON.plan=auto
    $SIPHON.plan_cache_dir=$PLAN_CACHE
    $SIPHON.startup_check=true
    $SIPHON.verify=false
    $SIPHON.model_dir=$MODEL_PATH
    $SIPHON.trainer_engine_config.tensor_model_parallel_size=$TTP
    $SIPHON.trainer_engine_config.pipeline_model_parallel_size=$TPP
    $SIPHON.trainer_engine_config.context_parallel_size=1
    $SIPHON.trainer_engine_config.expert_model_parallel_size=$TEP
    $SIPHON.trainer_engine_config.expert_tensor_parallel_size=1
    $SIPHON.trainer_engine_config.sequence_parallel=false
    $SIPHON.trainer_engine_config.data_parallel=$DATA_PARALLEL
    $SIPHON.trainer_engine_config.seed=42
    $SIPHON.trainer_engine_config.build_optimizer=false
    $SIPHON.vllm_engine_kwargs.tensor_parallel_size=$VTP
    $SIPHON.vllm_engine_kwargs.dtype=bfloat16
    $SIPHON.vllm_engine_kwargs.enable_expert_parallel=$([ "$VEP" = 1 ] && echo true || echo false)
  )
else
  SYNC_ARGS=(actor_rollout_ref.rollout.checkpoint_engine.backend=$BACKEND)
fi

cd "$VERL_DIR"
${PYTHON:-python} -m verl.trainer.main_ppo \
  model_engine=megatron \
  trainer.v1.trainer_mode=separate_async \
  trainer.v1.separate_async.num_warmup_batches=1 \
  trainer.v1.separate_async.parameter_sync_step=$PARAMETER_SYNC_STEP \
  trainer.v1.separate_async.hybrid_rollout.enable_switch=False \
  trainer.v1.sampler.max_off_policy_threshold=8 \
  trainer.v1.sampler.max_off_policy_strategy=drop \
  transfer_queue.enable=True \
  algorithm.adv_estimator=grpo \
  algorithm.use_kl_in_reward=False \
  algorithm.rollout_correction.bypass_mode=False \
  data.train_files="['${DATA_DIR}/train.parquet']" \
  data.val_files="['${DATA_DIR}/test.parquet']" \
  data.prompt_key=prompt \
  data.return_raw_chat=True \
  data.train_batch_size=$((PARAMETER_SYNC_STEP * PPO_MINI_BATCH_SIZE)) \
  data.gen_batch_size=1 \
  data.max_prompt_length=512 \
  data.max_response_length=256 \
  data.filter_overlong_prompts=True \
  data.truncation=left \
  actor_rollout_ref.model.path="$MODEL_PATH" \
  actor_rollout_ref.model.use_remove_padding=True \
  actor_rollout_ref.actor.optim.lr=1e-6 \
  actor_rollout_ref.actor.optim.lr_warmup_steps=-1 \
  actor_rollout_ref.actor.ppo_mini_batch_size=$PPO_MINI_BATCH_SIZE \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.actor.use_dynamic_bsz=${DYNAMIC_BSZ:-False} \
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu=4096 \
  actor_rollout_ref.actor.use_kl_loss=False \
  actor_rollout_ref.actor.entropy_coeff=0 \
  actor_rollout_ref.actor.megatron.param_offload=False \
  actor_rollout_ref.actor.megatron.optimizer_offload=False \
  actor_rollout_ref.actor.megatron.tensor_model_parallel_size=$TTP \
  actor_rollout_ref.actor.megatron.pipeline_model_parallel_size=$TPP \
  actor_rollout_ref.actor.megatron.expert_model_parallel_size=$TEP \
  actor_rollout_ref.actor.megatron.expert_tensor_parallel_size=1 \
  "${MOE_ARGS[@]}" \
  "${BSZ_ARGS[@]}" \
  ++actor_rollout_ref.actor.megatron.override_transformer_config.attention_backend=${ATTN_BACKEND:-fused} \
  ++actor_rollout_ref.ref.megatron.override_transformer_config.attention_backend=${ATTN_BACKEND:-fused} \
  "${FSDP_ARGS[@]}" \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.mode=async \
  actor_rollout_ref.rollout.nnodes=$ROLLOUT_NODES \
  actor_rollout_ref.rollout.n_gpus_per_node=$N_ROLLOUT \
  actor_rollout_ref.rollout.tensor_model_parallel_size=$VTP \
  actor_rollout_ref.rollout.expert_parallel_size=$VEPS \
  "${VLLM_ARGS[@]}" \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
  actor_rollout_ref.rollout.enforce_eager=${ENFORCE_EAGER:-True} \
  +actor_rollout_ref.rollout.enable_sleep_mode=False \
  actor_rollout_ref.rollout.free_cache_engine=False \
  actor_rollout_ref.rollout.load_format=auto \
  actor_rollout_ref.rollout.n=2 \
  actor_rollout_ref.rollout.calculate_log_probs=True \
  actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=${DYNAMIC_BSZ:-False} \
  actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=4096 \
  "${SYNC_ARGS[@]}" \
  reward.reward_manager.name=dapo \
  trainer.logger='["console"]' \
  trainer.project_name=siphon_verl_smoke \
  trainer.experiment_name=$RUN_NAME \
  trainer.val_before_train=False \
  trainer.resume_mode=disable \
  trainer.nnodes=$TRAIN_NODES \
  trainer.n_gpus_per_node=$N_TRAIN \
  trainer.save_freq=-1 \
  trainer.test_freq=-1 \
  trainer.total_epochs=1 \
  trainer.total_training_steps=$STEPS \
  ray_kwargs.ray_init.runtime_env.py_executable=null \
  +ray_kwargs.ray_init.runtime_env.worker_process_setup_hook=siphon.preload.mori \
  2>&1 | tee $LOGDIR/$RUN_NAME.log

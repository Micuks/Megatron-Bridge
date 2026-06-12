from pathlib import Path

from megatron.bridge.models.conversion.auto_bridge import AutoBridge
from megatron.bridge.recipes.common import _pretrain_common, _sft_common
from megatron.bridge.recipes.qwen.qwen3_moe import apply_flex_dispatcher_backend
from megatron.bridge.training.config import ConfigContainer
from megatron.bridge.training.mixed_precision import bf16_mixed
import torch


def qwen3_30b_a3b_local_pretrain_config(hf_path: str | None = None) -> ConfigContainer:
    """Pretrain config, supports --hf_path for local model directory."""
    cfg = _pretrain_common()

    model_path = hf_path or "Qwen/Qwen3-30B-A3B"
    cfg.model = AutoBridge.from_hf_pretrained(model_path, trust_remote_code=True).to_megatron_provider(
        load_weights=True
    )
    cfg.tokenizer.tokenizer_model = model_path

    cfg.model.tensor_model_parallel_size = 4
    cfg.model.pipeline_model_parallel_size = 2
    cfg.model.expert_model_parallel_size = 4
    cfg.model.expert_tensor_parallel_size = 1
    cfg.model.sequence_parallel = True
    cfg.model.seq_length = 4096
    cfg.model.init_method_std = 0.02

    cfg.train.global_batch_size = 32
    cfg.train.micro_batch_size = 1
    cfg.train.train_iters = 100
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 100

    cfg.model.moe_token_dispatcher_type = "alltoall"
    cfg.model.moe_flex_dispatcher_backend = "deepep"
    cfg.model.moe_hybridep_num_sms = 16
    cfg.model.moe_router_fusion = False
    cfg.model.moe_permute_fusion = True
    cfg.model.moe_grouped_gemm = True
    cfg.model.moe_router_force_load_balancing = False
    cfg.model.moe_shared_expert_overlap = False
    cfg.model.moe_router_padding_for_fp8 = False

    cfg.model.transformer_impl = "transformer_engine"
    cfg.model.cross_entropy_loss_fusion = True
    cfg.model.cross_entropy_fusion_impl = "te"
    cfg.model.cuda_graph_impl = "none"
    cfg.model.cuda_graph_scope = "full"
    cfg.model.cuda_graph_warmup_steps = 3

    cfg.mixed_precision = bf16_mixed()

    cfg.model.recompute_granularity = "full"
    cfg.model.recompute_method = "uniform"
    cfg.model.recompute_num_layers = 1

    cfg.optimizer.use_precision_aware_optimizer = False
    cfg.ddp.grad_reduce_in_fp32 = True
    cfg.ddp.overlap_grad_reduce = True
    cfg.ddp.overlap_param_gather = True
    cfg.ddp.average_in_collective = True
    cfg.ddp.use_distributed_optimizer = True
    cfg.ddp.check_for_nan_in_grad = True

    apply_flex_dispatcher_backend(cfg.model, cfg.model.moe_flex_dispatcher_backend)
    return cfg


def qwen3_30b_a3b_local_sft_config(hf_path: str | None = None) -> ConfigContainer:
    """SFT config, supports --hf_path for local model directory."""
    cfg = _sft_common()

    model_path = hf_path or "Qwen/Qwen3-30B-A3B"
    cfg.model = AutoBridge.from_hf_pretrained(model_path, trust_remote_code=True).to_megatron_provider(
        load_weights=True
    )
    cfg.tokenizer.tokenizer_model = model_path

    cfg.model.tensor_model_parallel_size = 4
    cfg.model.pipeline_model_parallel_size = 2
    cfg.model.expert_model_parallel_size = 4
    cfg.model.expert_tensor_parallel_size = 1
    cfg.model.sequence_parallel = True
    cfg.model.seq_length = 2048

    cfg.train.global_batch_size = 32
    cfg.train.micro_batch_size = 1
    cfg.train.train_iters = 500
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 100

    cfg.scheduler.lr_warmup_iters = 20
    cfg.scheduler.lr_decay_iters = 500
    cfg.optimizer.lr = 2e-5
    cfg.optimizer.adam_beta2 = 0.95

    cfg.model.moe_token_dispatcher_type = "alltoall"
    cfg.model.moe_flex_dispatcher_backend = None
    cfg.model.moe_hybridep_num_sms = 16
    cfg.model.moe_router_fusion = False
    cfg.model.moe_permute_fusion = True
    cfg.model.moe_grouped_gemm = True
    cfg.model.moe_router_force_load_balancing = False
    cfg.model.moe_shared_expert_overlap = False
    cfg.model.moe_router_padding_for_fp8 = False

    cfg.model.transformer_impl = "transformer_engine"
    cfg.model.cross_entropy_loss_fusion = True
    cfg.model.cross_entropy_fusion_impl = "te"
    cfg.model.cuda_graph_impl = "none"
    cfg.model.cuda_graph_scope = "full"
    cfg.model.cuda_graph_warmup_steps = 3

    cfg.mixed_precision = bf16_mixed()

    cfg.model.recompute_granularity = "full"
    cfg.model.recompute_method = "uniform"
    cfg.model.recompute_num_layers = 1

    cfg.optimizer.use_precision_aware_optimizer = True
    cfg.optimizer.offload_optimizer_states = False
    cfg.optimizer.main_params_dtype = torch.float32
    cfg.optimizer.exp_avg_dtype = torch.bfloat16
    cfg.optimizer.exp_avg_sq_dtype = torch.bfloat16
    cfg.ddp.grad_reduce_in_fp32 = False
    cfg.ddp.overlap_grad_reduce = True
    cfg.ddp.overlap_param_gather = True
    cfg.ddp.average_in_collective = True
    cfg.ddp.use_distributed_optimizer = True
    cfg.ddp.check_for_nan_in_grad = True

    apply_flex_dispatcher_backend(cfg.model, cfg.model.moe_flex_dispatcher_backend)
    return cfg

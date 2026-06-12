import torch

from megatron.bridge.models.conversion.auto_bridge import AutoBridge
from megatron.bridge.recipes.common import _pretrain_common
from megatron.bridge.recipes.deepseek.deepseek_v4 import set_deepseek_v4_pipeline_model_parallel_layout
from megatron.bridge.training.config import ConfigContainer
from megatron.bridge.training.mixed_precision import bf16_mixed


def deepseek_v4_flash_local_pretrain_config(hf_path=None):
    """DeepSeek-V4-Flash mock pretrain — config only, no weights needed."""
    cfg = _pretrain_common()
    path = hf_path or "/share_l3/wuqingliu/datasets/dpsv4_config"
    cfg.model = AutoBridge.from_hf_pretrained(path, trust_remote_code=True).to_megatron_provider(load_weights=False)

    cfg.model.tensor_model_parallel_size = 1
    cfg.model.pipeline_model_parallel_size = 4
    cfg.model.pipeline_dtype = torch.bfloat16
    cfg.model.virtual_pipeline_model_parallel_size = None
    cfg.model.context_parallel_size = 1
    cfg.model.expert_model_parallel_size = 8
    cfg.model.expert_tensor_parallel_size = 1
    cfg.model.sequence_parallel = False
    cfg.model.seq_length = 4096
    cfg.model.params_dtype = torch.bfloat16

    cfg.model.account_for_embedding_in_pipeline_split = False
    cfg.model.account_for_loss_in_pipeline_split = False
    set_deepseek_v4_pipeline_model_parallel_layout(cfg.model)

    cfg.model.transformer_impl = "transformer_engine"
    cfg.model.attention_backend = None
    cfg.model.use_fused_mhc = False
    cfg.model.enable_hyper_connections = False
    cfg.model.attention_softmax_in_fp32 = True
    cfg.model.apply_rope_fusion = False
    cfg.model.experimental_attention_variant = "dsv4_hybrid"
    cfg.model.dsa_indexer_loss_coeff = 0.0

    cfg.train.train_iters = 100
    cfg.train.global_batch_size = 128
    cfg.train.micro_batch_size = 1
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 100

    cfg.model.cuda_graph_impl = "none"
    cfg.model.cuda_graph_scope = "full"
    cfg.model.cuda_graph_warmup_steps = 3

    cfg.model.moe_token_dispatcher_type = "alltoall"
    cfg.model.moe_flex_dispatcher_backend = "deepep"
    cfg.model.moe_router_fusion = False
    cfg.model.moe_permute_fusion = True
    cfg.model.moe_grouped_gemm = True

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

    cfg.rerun_state_machine.check_for_nan_in_loss = True
    cfg.rerun_state_machine.check_for_nan_in_grad = True

    cfg.logger.log_interval = 10
    cfg.validation.eval_interval = 50
    cfg.validation.eval_iters = 10

    cfg.scheduler.lr_warmup_iters = 10
    cfg.scheduler.lr_decay_iters = 100

    cfg.checkpoint.save_interval = 100
    cfg.checkpoint.save = "/share_l3/wuqingliu/checkpoints/dpsv4-flash-mock"

    cfg.model.cross_entropy_fusion_impl = "native"
    cfg.model.cross_entropy_loss_fusion = False

    return cfg


def deepseek_v4_flash_local_pretrain_mini_config(hf_path=None):
    """Tiny DPSv4-Flash mock pretrain: PP=1 EP=8 (no layout needed), 8 layers, 16 experts."""
    cfg = deepseek_v4_flash_local_pretrain_config(hf_path=hf_path)

    cfg.model.tensor_model_parallel_size = 1
    cfg.model.pipeline_model_parallel_size = 1
    cfg.model.expert_model_parallel_size = 8
    cfg.model.expert_tensor_parallel_size = 1
    cfg.model.pipeline_model_parallel_layout = None
    cfg.model.num_layers_in_first_pipeline_stage = None
    cfg.model.num_layers_in_last_pipeline_stage = None

    cfg.model.num_layers = 8
    cfg.model.num_moe_experts = 16
    cfg.model.num_experts_per_tok = 2
    cfg.model.mtp_num_layers = 0
    # cfg.model.csa_compress_ratios = [0, 4, 128, 4, 128, 4, 0, 0]
    cfg.model.csa_compress_ratios = [0, 0, 0, 0, 0, 0, 0, 0]
    cfg.model.moe_layer_freq = [1, 1, 1, 1, 1, 1, 1, 1]

    cfg.train.global_batch_size = 8
    cfg.train.micro_batch_size = 1

    return cfg


def deepseek_v4_flash_local_pretrain_mini_compress_config(hf_path=None):
    """Tiny DPSv4-Flash mock pretrain with CSA compress ratios=[0,0,4,128,4,128,4,0].

    Identical to the window-only mini config but with seq_length=1024 to stay
    within 80 GB VRAM when CSA compressors (ratio=4 DSA Indexer, ratio=128
    full-compress KV) are active.
    """
    cfg = deepseek_v4_flash_local_pretrain_mini_config(hf_path=hf_path)

    cfg.model.csa_compress_ratios = [0, 0, 4, 128, 4, 128, 4, 0]
    cfg.model.seq_length = 1024

    return cfg

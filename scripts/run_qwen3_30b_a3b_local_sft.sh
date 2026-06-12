#!/bin/bash
cat > /tmp/hostfile << 'EOF'
aiplatform-wlf3-ge97-39.idchb2az3.hb2.kwaidc.com slots=8
EOF

mpirun -np 8 --hostfile /tmp/hostfile --allow-run-as-root \
    -x MASTER_ADDR=localhost \
    -x MASTER_PORT=29500 \
    /share_l3/wuqingliu/Megatron-Bridge/scripts/mpi_rank_wrapper.sh \
        scripts/training/run_recipe.py \
        --recipe qwen3_30b_a3b_local_sft_config \
        --dataset llm-finetune-preloaded \
        --hf_path /share_l3/wuqingliu/checkpoints/Qwen3-30B-A3B-Instruct-2507 \
        dataset.dataset_root=/share_l3/wuqingliu/datasets/alpaca_zh_sft \
        train.train_iters=500 \
        optimizer.lr=2e-5

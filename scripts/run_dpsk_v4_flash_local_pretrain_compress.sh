#!/bin/bash
cat > /tmp/hostfile << 'HOSTEOF'
aiplatform-wlf3-ge97-39.idchb2az3.hb2.kwaidc.com slots=8
HOSTEOF

mpirun -np 8 --hostfile /tmp/hostfile --allow-run-as-root \
    -x MASTER_ADDR=localhost \
    -x MASTER_PORT=29501 \
    /share_l3/wuqingliu/Megatron-Bridge/scripts/mpi_rank_wrapper.sh \
        scripts/training/run_recipe.py \
        --recipe deepseek_v4_flash_local_pretrain_mini_compress_config \
        --dataset llm-pretrain-mock \
        --hf_path /share_l3/wuqingliu/datasets/dpsv4_mini_config \
        tokenizer.tokenizer_model=/share_l3/wuqingliu/datasets/dpsv4_mini_config \
        train.train_iters=20

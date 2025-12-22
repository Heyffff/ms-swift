CUDA_VISIBLE_DEVICES=1,2,3,5,6,7 \
NPROC_PER_NODE=6 \
swift sft \
    --model /ssd3/heyifan02/bishe/model/Qwen3-8B \
    --train_type full \
    --dataset /ssd3/heyifan02/bishe/longcite/train/subset_1w.jsonl \
    --columns '{"prompt": "query", "response": "response"}' \
    --use_chat_template false \
    --torch_dtype bfloat16 \
    --num_train_epochs 2 \
    --per_device_train_batch_size 1 \
    --per_device_eval_batch_size 1 \
    --learning_rate 1e-5 \
    --gradient_accumulation_steps 4 \
    --eval_steps 500 \
    --save_steps 500 \
    --save_total_limit 2 \
    --logging_steps 5 \
    --max_length 10000 \
    --output_dir output_qwen3_8b_sft_full \
    --warmup_ratio 0.05 \
    --dataloader_num_workers 6 \
    --deepspeed zero2

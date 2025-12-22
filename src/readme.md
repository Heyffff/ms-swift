bishe/ms-swift/swift/llm/infer/infer_engine/pt_engine.py
bishe/ms-swift/src/*

# transformers库
miniconda3/envs/swift/lib/python3.10/site-packages/transformers/models/qwen3/modeling_qwen3.py

# 推理参数
--gradient_accumulation_steps 1    # 指定的GPU一起推理一次(每个GPU一次一个rollout) 就叫一次step
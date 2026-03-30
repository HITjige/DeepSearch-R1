export HF_ENDPOINT=https://hf-mirror.com

huggingface-cli download PeterJinGo/nq_hotpotqa_train \
--resume-download \
--repo-type dataset \
--local-dir ./data \
--local-dir-use-symlinks False
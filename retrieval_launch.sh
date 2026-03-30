export CUDA_VISIBLE_DEVICES=0,1,2,3
file_path=/home/eeg2img/eeg2img/Search-R1-main/NQ_dataset
index_file=$file_path/e5_Flat.index
corpus_file=$file_path/wiki-18.jsonl
retriever_name=e5
# retriever_path=intfloat/e5-base-v2
retriever_path=/home/eeg2img/.cache/huggingface/hub/models--intfloat--e5-base-v2/snapshots/f52bf8ec8c7124536f0efb74aca902b2995e5bcd

nohup python search_r1/search/retrieval_server.py --index_path $index_file \
                                            --corpus_path $corpus_file \
                                            --topk 3 \
                                            --retriever_name $retriever_name \
                                            --retriever_model $retriever_path \
                                            --faiss_gpu \
                                            > retriever.log 2>&1 &
# 开启一个搜索模型，可以返回对应文本

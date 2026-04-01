#!/bin/bash
#SBATCH --partition=trustlab
#SBATCH --gres=gpu:1
#SBATCH --time=infinite
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --output=slurm_logs/output_%j.txt 

source /work/was598/miniconda3/etc/profile.d/conda.sh
conda activate fl_lora



# 现在的设定：全精度，mpqa和mrpc用25个epochs，
# Sst-2砍到2w，10个epochs

# mpqa
dataset=mpqa
res_dir=./5_17_riemann_${dataset}_dir1/
mkdir $res_dir
lr=30e-4
dir=1
python Fed_fixLora.py --rounds 25 --train_batch_size 16 --eval_batch_size 128 --max_seq_length 256 --dir_alpha $dir --lora_alpha 2 --lr $lr --path ./flearn/configs/LORA/${dataset}.json | tee ${res_dir}${dataset}_lr_${lr}_dir_${dir}.txt

# # mpqa
# dataset=mpqa
# res_dir=./5_17_riemann_${dataset}_dir1/
# mkdir $res_dir
# lr=40e-4
# dir=1
# python Fed_fixLora.py --rounds 25 --train_batch_size 16 --eval_batch_size 128 --max_seq_length 256 --dir_alpha $dir --lora_alpha 2 --lr $lr --path ./flearn/configs/LORA/${dataset}.json | tee ${res_dir}${dataset}_lr_${lr}_dir_${dir}.txt


# # mpqa
# dataset=mpqa
# res_dir=./5_17_riemann_${dataset}_dir1/
# mkdir $res_dir
# lr=45e-4
# dir=1
# python Fed_fixLora.py --rounds 25 --train_batch_size 16 --eval_batch_size 128 --max_seq_length 256 --dir_alpha $dir --lora_alpha 2 --lr $lr --path ./flearn/configs/LORA/${dataset}.json | tee ${res_dir}${dataset}_lr_${lr}_dir_${dir}.txt


# # mrpc
# dataset=mrpc
# res_dir=./5_13_new_setting_${dataset}/
# mkdir $res_dir
# lr=5e-4
# dir=5
# python Fed_fixLora.py --rounds 25 --train_batch_size 16 --eval_batch_size 128 --max_seq_length 128 --dir_alpha $dir --lora_alpha 8 --lr $lr --path ./flearn/configs/LORA/${dataset}.json | tee ${res_dir}${dataset}_lr_${lr}_dir_${dir}.txt


# wait
# 这个跑完了
# # sst-2
# dataset=sst-2
# res_dir=./5_13_new_setting_${dataset}/
# mkdir $res_dir
# lr=4e-4
# dir=5
# python Fed_fixLora.py --rounds 10 --train_batch_size 32 --eval_batch_size 64 --max_seq_length 128 --dir_alpha $dir --lora_alpha 16 --lr $lr --path ./flearn/configs/LORA/${dataset}.json | tee ${res_dir}${dataset}_lr_${lr}_dir_${dir}.txt


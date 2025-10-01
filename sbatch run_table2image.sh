#!/bin/bash
#SBATCH --account=def-arashmoh
#SBATCH --job-name=train
#SBATCH --gpus-per-node=a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=train_%j.out

module load python/3.10 cuda/11.8
source /project/def-arashmoh/shahab33/Rohollah/projects/FeDK2P/FeDK2P/fedk2p/bin/activate

python run_vif.py \
    --csv /project/def-arashmoh/shahab33/data/your_dataset.csv \
    --save_dir /project/def-arashmoh/shahab33/Rohollah/projects/FeDK2P/models/model
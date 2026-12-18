#!/bin/bash


#SBATCH --job-name=p4_vio_train_fusion
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-gpu=4
#SBATCH --mem=64G
#SBATCH --gres=gpu:rtx_pro_6000_b:1
#SBATCH -p quick
#SBATCH -t 9:00:00

cd "${SLURM_SUBMIT_DIR:-$PWD}/Code" || exit 1

export PYTHONUNBUFFERED=1

NUM_WORKERS=${SLURM_CPUS_PER_GPU:-4}

# Verify GPU
echo "==== GPU Check ===="
python -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"

GPU_NAME=$(python -c "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')")
echo "===== Starting Fusion training on ${GPU_NAME} (num_workers=${NUM_WORKERS}) ====="
python -m Phase2.train --model fusion --epochs 100 --device cuda --num_workers ${NUM_WORKERS}
echo "===== Fusion done ====="

#!/bin/bash


#SBATCH --job-name=p4_vio_eval
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH -N 1
#SBATCH -n 4
#SBATCH --mem=32G
#SBATCH --gres=gpu:rtx_pro_6000_b:1
#SBATCH -p quick
#SBATCH -t 1:00:00

cd "${SLURM_SUBMIT_DIR:-$PWD}/Code" || exit 1

export PYTHONUNBUFFERED=1

echo "===== Running Evaluation ====="
python -m Phase2.evaluate --device cuda
echo "===== Evaluation done ====="

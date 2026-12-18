#!/bin/bash


#SBATCH --job-name=p4_vio_datagen
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH -N 1
#SBATCH -n 4
#SBATCH --mem=16G
#SBATCH -p quick
#SBATCH -t 1:00:00

cd "${SLURM_SUBMIT_DIR:-$PWD}/Code" || exit 1

export PYTHONUNBUFFERED=1

echo "===== Starting data generation pipeline ====="
python -m phase2_deep_vio.pipeline --config phase2_deep_vio/config.runtime.json
echo "===== Data generation done ====="

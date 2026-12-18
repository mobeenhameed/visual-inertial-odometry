#!/bin/bash



#SBATCH --job-name=p4_vio_train
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH -N 1
#SBATCH -n 4
#SBATCH --mem=64G
#SBATCH --gres=gpu:rtx_pro_6000_b:1
#SBATCH -p quick
#SBATCH -t 9:00:00


cd "${SLURM_SUBMIT_DIR:-$PWD}/Code" || exit 1

export PYTHONUNBUFFERED=1

echo "===== Starting Vision training ====="
python -m Phase2.train --model vision --epochs 100 --device cuda
echo "===== Vision done ====="

echo "===== Starting IMU training ====="
python -m Phase2.train --model imu --epochs 100 --device cuda
echo "===== IMU done ====="

echo "===== Starting Fusion training ====="
python -m Phase2.train --model fusion --epochs 100 --device cuda
echo "===== Fusion done ====="

echo "===== Running Evaluation ====="
python -m Phase2.evaluate --device cuda
echo "===== All done ====="

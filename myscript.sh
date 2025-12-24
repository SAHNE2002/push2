#!/bin/bash
#SBATCH --job-name=Prscan
#SBATCH --partition=solar
#SBATCH --array=0-6
#SBATCH --time=7-00:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --output=logs/out_%A_%a.txt
#SBATCH --error=logs/err_%A_%a.txt

set -euo pipefail

echo "Workdir: $(pwd)"
echo "SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID:-}"
echo "SLURM_ARRAY_TASK_COUNT=${SLURM_ARRAY_TASK_COUNT:-}"
echo "Host: $(hostname)"

# (Optional but recommended) prevent BLAS oversubscription
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

# load modules / activate venv as needed
#module load python
# source venv/bin/activate

python --version
python run2big.py

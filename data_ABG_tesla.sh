#!/bin/bash
#SBATCH --job-name=data_ABG_tesla
#SBATCH -o data_ABG_tesla.out
#SBATCH -e data_ABG_tesla.err
#SBATCH --mail-type=ALL
#SBATCH --mail-user=kvsaiakhil@tamu.edu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:tesla:1   # gpu:a100:4 or gpu:tesla:4 | format gpu:<gpu_name>:<count>
#SBATCH --partition=gpu-research
#SBATCH --qos=olympus-research-gpu
#SBATCH --time=2:00:00

# CUDA 11.8 environment variables
export PATH="/usr/local/cuda-11.8/bin:$PATH"
export LD_LIBRARY_PATH="/usr/local/cuda-11.8/lib64:$LD_LIBRARY_PATH"
export CUDA_HOME="/usr/local/cuda-11.8"
export CUDA_PATH="/usr/local/cuda-11.8"

# Activate CONDA environment
source $(conda info --base)/etc/profile.d/conda.sh
conda activate /mnt/shared-scratch/Gratz_P/kvsaiakhil/Anaconda3/envs/gaussian_splatting

echo "=== ENVIRONMENT VERIFICATION ==="
which python
python -c "import torch; print(f'PyTorch version: {torch.__version__}')"
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"

# Timing capture for training only
echo "Training started at: $(date)"
start_time=$(date +%s)

python train.py -s "/mnt/shared-scratch/Gratz_P/kvsaiakhil/training_data/data_ABG" -m "./output_tesla/data_ABG" --eval

end_time=$(date +%s)
elapsed=$((end_time - start_time))
echo "Training ended at: $(date)"
echo "Training elapsed seconds: $elapsed"
printf "Training elapsed time: %02d:%02d:%02d\n" $((elapsed/3600)) $(( (elapsed%3600)/60 )) $((elapsed%60))

# Metrics (not included in timing)
python compute_scene_metrics.py -s "/mnt/shared-scratch/Gratz_P/kvsaiakhil/training_data/data_ABG" -m "./output_tesla/data_ABG" --eval

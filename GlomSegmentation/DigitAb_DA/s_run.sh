#!/bin/sh
#SBATCH --account=sarder-hubmap
#SBATCH --qos=sarder-hubmap
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem-per-cpu=8000mb
#SBATCH --partition=hpg-turin
#SBATCH --gpus=1
#SBATCH --time=48:00:00
#SBATCH --output=pred.out
#SBATCH --job-name="ima-pred"
echo "SLURM_JOBID="$SLURM_JOBID
echo "SLURM_JOB_NODELIST="$SLURM_JOB_NODELIST
echo "SLURM_NNODES="$SLURM_NNODES
echo "SLURMTMPDIR="$SLURMTMPDIR

echo "working directory = "$SLURM_SUBMIT_DIR
ulimit -s unlimited
module list
which python

echo "Launch job"
CUDA_LAUNCH_BLOCKING=1
tport=$((12000 + RANDOM % 50000))
echo "tport="$tport
ngpu=1

python -m torch.distributed.launch \
    --nproc_per_node=${ngpu} \
    --node_rank=0 \
    --local-rank=0 \
    --master_port=${tport} \
    predict_semi.py \
    --config=./exps/citys_semi372/config_semi_wsi_DA.yaml --seed 2 --port ${tport}


echo "All Done!"

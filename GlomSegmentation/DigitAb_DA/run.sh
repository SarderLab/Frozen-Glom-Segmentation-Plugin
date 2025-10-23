#!/bin/sh
#SBATCH --account=sarder-hubmap
#SBATCH --qos=sarder-hubmap
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --mem-per-cpu=8000mb
#SBATCH --partition=hpg-b200
#SBATCH --gpus=1
#SBATCH --time=120:00:00
#SBATCH --output=pt.out
#SBATCH --job-name="pt"
echo "SLURM_JOBID="$SLURM_JOBID
echo "SLURM_JOB_NODELIST="$SLURM_JOB_NODELIST
echo "SLURM_NNODES="$SLURM_NNODES
echo "SLURMTMPDIR="$SLURMTMPDIR

echo "working directory = "$SLURM_SUBMIT_DIR
ulimit -s unlimited
module list
which python

echo "Launch job"
export CUDA_LAUNCH_BLOCKING=1
#tport=55476
tport=$((12000 + RANDOM % 50000))
echo "tport="$tport
ngpu=1
echo $SLURM_PROCID

python -m torch.distributed.launch \
    --nproc_per_node=${ngpu} \
    --node_rank=0 \
    --local_rank=0 \
    --master_port=${tport} \
    train_DA_test.py \
    --config=/home/nlucarelli/iMAS/exps/citys_semi372/config_semi_wsi_DA.yaml --seed 2 --port ${tport}


echo "All Done!"

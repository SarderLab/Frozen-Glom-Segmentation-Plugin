#!/bin/sh
#SBATCH --account=pinaki.sarder
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=4000mb
#SBATCH --partition=hpg-turin
#SBATCH --gpus=1
#SBATCH --time=12:00:00
#SBATCH --output=logs/pred_%j.out
#SBATCH --job-name="ima-pred"

#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=anish.tatke@ufl.edu

echo "SLURM_JOBID="$SLURM_JOBID
echo "SLURM_JOB_NODELIST="$SLURM_JOB_NODELIST
echo "SLURM_NNODES="$SLURM_NNODES
echo "SLURMTMPDIR="$SLURMTMPDIR

echo "working directory="$SLURM_SUBMIT_DIR
ulimit -s unlimited
date
module list
which python

echo "Launch job"
CUDA_LAUNCH_BLOCKING=1

DATA_DIR=/orange/pinaki.sarder/anish.tatke/iMAS/Test_pred

python file_fill.py --path ${DATA_DIR}

echo "Starting Prediction Script"

python predict_semi.py --config=./exps/citys_semi372/config_semi_wsi_DA.yaml --seed 2

chmod 755 -R ${DATA_DIR}

echo "All Done!"

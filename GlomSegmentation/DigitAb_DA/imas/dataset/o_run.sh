#!/bin/sh
#SBATCH --account=sarder-hubmap
#SBATCH --qos=sarder-hubmap
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=8000mb
#SBATCH --partition=hpg-default
#SBATCH --time=24:00:00
#SBATCH --output=annotation.out
#SBATCH --job-name="Overlay"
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
python3 sample_test.py
echo "All Done!"

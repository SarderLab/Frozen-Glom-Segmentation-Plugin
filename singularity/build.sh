#!/bin/sh
#SBATCH --account=sarder-hubmap
#SBATCH --qos=sarder-hubmap
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8000mb
#SBATCH --partition=hpg-default
#SBATCH --time=72:00:00
#SBATCH --output=build.out
#SBATCH --job-name="Build"
echo "SLURM_JOBID="$SLURM_JOBID
echo "SLURM_JOB_NODELIST="$SLURM_JOB_NODELIST
echo "SLURM_NNODES="$SLURM_NNODES
echo "SLURMTMPDIR="$SLURMTMPDIR

echo "working directory = "$SLURM_SUBMIT_DIR
ulimit -s unlimited

module load apptainer
module list

apptainer build --force /orange/pinaki.sarder/nlucarelli/det3_v2.sif Singularity


echo "All Done!"

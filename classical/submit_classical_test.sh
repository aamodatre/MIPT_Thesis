#!/bin/bash
#SBATCH --job-name=cliff_dinf_v2_array_maxL128
#SBATCH --array=1
#SBATCH --qos=normal
#SBATCH --partition=cpu
#SBATCH --output=%A_%x_%a.out
#SBATCH --error=%A_%x_%a.err
#SBATCH --nodes=1                   # node count
#SBATCH --ntasks=1                  # total number of tasks across all nodes
#SBATCH --cpus-per-task=10          # cpu-cores per task (>1 if multi-threaded tasks)
#SBATCH --mem-per-cpu=4G            # memory per cpu-core (4G is default)
#SBATCH --time=47:59:59             # maximum time needed (HH:MM:SS)
# #SBATCH --mail-type=begin        # send email when job begins
# #SBATCH --mail-type=end          # send email when job ends
# #SBATCH --mail-user=<YourNetID>@princeton.edu

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
time python3 runfile_classical.py $SLURM_ARRAY_TASK_ID
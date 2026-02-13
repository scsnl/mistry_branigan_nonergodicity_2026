#!/bin/bash
#SBATCH -J im_proc
#SBATCH -o /oak/stanford/groups/menon/projects/branigan/2023_abcd_glm/jobs/preprocess/%x_%A_%a.out
#SBATCH -e /oak/stanford/groups/menon/projects/branigan/2023_abcd_glm/jobs/preprocess/%x_%A_%a.err
#SBATCH -t 0-16
#SBATCH -p normal,owners
#SBATCH --array=0-99
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=8G


source /home/users/branigan/miniconda3/bin/activate /home/users/branigan/miniconda3/envs/ni2
ml biology fsl
export FSLOUTPUTTYPE=NIFTI
python /oak/stanford/groups/menon/projects/branigan/2023_abcd_glm/scripts/taskfmri/1_preprocess/im_proc.py
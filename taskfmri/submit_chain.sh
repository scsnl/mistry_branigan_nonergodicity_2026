#!/usr/bin/env bash
set -euo pipefail


# This script submits jobs to run all analysis (from fMRI preprocessing to 
# group-level aggregation of results) in sequence.


extract_jobid() {
  awk '/Submitted batch job/ {print $NF}'
}

taskfmri='/oak/stanford/groups/menon/projects/branigan/2023_abcd_glm/scripts/taskfmri'
source /home/users/branigan/miniconda3/bin/activate /home/users/branigan/miniconda3/envs/ni2

# Full chain:
sbatch_out=$(sbatch "$taskfmri/1_preprocess/im_proc.sh" | extract_jobid)
sbatch_out=$(python "$taskfmri/2_design/run_design.py" "afterok:$sbatch_out" | extract_jobid)
sbatch_out=$(python "$taskfmri/3_individualstats/run_individualstats.py" "afterok:$sbatch_out" | extract_jobid)
sbatch_out=$(python "$taskfmri/3_individualstats/run_individualstats_oom.py" "afterok:$sbatch_out" | extract_jobid)
sbatch_out=$(python "$taskfmri/4_groupstats/run_groupstats_one_sample_WB.py" "afterok:$sbatch_out" | extract_jobid)
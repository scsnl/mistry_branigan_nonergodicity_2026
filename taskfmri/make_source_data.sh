#!/usr/bin/env bash
set -euo pipefail


# Make Source Data File.


RESULTS=/oak/stanford/groups/menon/projects/branigan/2023_abcd_glm/results

# Figure 3
mkdir -p $RESULTS/taskfmri/Source_data/Fig3
cp $RESULTS/taskfmri/more_second_level/permutations/2025_07_26/between_subjects.csv $RESULTS/taskfmri/Source_data/Fig3
cp $RESULTS/taskfmri/more_second_level/permutations/2025_07_26/within_subjects.csv $RESULTS/taskfmri/Source_data/Fig3

# Figure 5
mkdir -p $RESULTS/taskfmri/Source_data/Fig5
cp $RESULTS/taskfmri/more_second_level/permutations/2025_07_26/between_subjects.csv $RESULTS/taskfmri/Source_data/Fig5
cp $RESULTS/taskfmri/more_second_level/permutations/2025_07_26/within_subjects.csv $RESULTS/taskfmri/Source_data/Fig5

# Figure 6
mkdir -p $RESULTS/taskfmri/Source_data/Fig6
cp $RESULTS/taskfmri/more_second_level/permutations/2025_07_26/rsa.csv $RESULTS/taskfmri/Source_data/Fig6

# Figure 7
mkdir -p $RESULTS/taskfmri/Source_data/Fig7
cp $RESULTS/taskfmri/more_second_level/permutations/2025_07_26/within_subjects.csv $RESULTS/taskfmri/Source_data/Fig7
cp $RESULTS/taskfmri/more_second_level/permutations/2025_07_26/subgroup_differences.csv $RESULTS/taskfmri/Source_data/Fig7

# Figure 8
mkdir -p $RESULTS/taskfmri/Source_data/Fig8
cp $RESULTS/taskfmri/more_second_level/resample/2025_07_26/ds_prob_proactivity.csv $RESULTS/taskfmri/Source_data/Fig8
cp $RESULTS/taskfmri/more_second_level/resample/2025_07_26/ds_proactive_delaying.csv $RESULTS/taskfmri/Source_data/Fig8
cp $RESULTS/taskfmri/more_second_level/resample/2025_07_26/ds_ssrt.csv $RESULTS/taskfmri/Source_data/Fig8
cp $RESULTS/taskfmri/more_second_level/resample/2025_07_26/rs_prob_proactivity.csv $RESULTS/taskfmri/Source_data/Fig8
cp $RESULTS/taskfmri/more_second_level/resample/2025_07_26/rs_proactive_delaying.csv $RESULTS/taskfmri/Source_data/Fig8
cp $RESULTS/taskfmri/more_second_level/resample/2025_07_26/rs_ssrt.csv $RESULTS/taskfmri/Source_data/Fig8

# SI Figure 2
mkdir -p $RESULTS/taskfmri/Source_data/SI_Fig2
cp $RESULTS/taskfmri/plotting/within_subjects_distributions/2025_07_26/rg_rt_s.csv $RESULTS/taskfmri/Source_data/SI_Fig2
cp $RESULTS/taskfmri/plotting/within_subjects_distributions/2025_07_26/sd_s.csv $RESULTS/taskfmri/Source_data/SI_Fig2
cp $RESULTS/taskfmri/plotting/within_subjects_distributions/2025_07_26/tauG_s.csv $RESULTS/taskfmri/Source_data/SI_Fig2
cp $RESULTS/taskfmri/plotting/within_subjects_distributions/2025_07_26/ts_ssrt_s.csv $RESULTS/taskfmri/Source_data/SI_Fig2

# SI Figure 3
mkdir -p $RESULTS/taskfmri/Source_data/SI_Fig3
cp $RESULTS/taskfmri/more_second_level/anatomical_nonergodicity/2025_07_26/anat_ne.csv $RESULTS/taskfmri/Source_data/SI_Fig3
cp $RESULTS/taskfmri/more_second_level/permutations/2025_07_26/between_subjects.csv $RESULTS/taskfmri/Source_data/SI_Fig3

# SI Figure 7
mkdir -p $RESULTS/taskfmri/Source_data/SI_Fig7
cp $RESULTS/taskfmri/plotting/reliability_group/group_level.csv $RESULTS/taskfmri/Source_data/SI_Fig7

# SI Figure 8
mkdir -p $RESULTS/taskfmri/Source_data/SI_Fig8
cp $RESULTS/taskfmri/plotting/rema/2025_11_19/rg_rt_s.csv $RESULTS/taskfmri/Source_data/SI_Fig8
cp $RESULTS/taskfmri/plotting/rema/2025_11_19/sd_s.csv $RESULTS/taskfmri/Source_data/SI_Fig8
cp $RESULTS/taskfmri/plotting/rema/2025_11_19/tauG_s.csv $RESULTS/taskfmri/Source_data/SI_Fig8
cp $RESULTS/taskfmri/plotting/rema/2025_11_19/ts_ssrt_s.csv $RESULTS/taskfmri/Source_data/SI_Fig8

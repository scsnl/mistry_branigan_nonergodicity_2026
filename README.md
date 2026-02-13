Code used in "Nonergodicity and Simpson's paradox in neurocognitive dynamics of cognitive control" (Mistry*, Branigan*, Gao, Cai, Menon).


# Brain-behavior relationships

To reproduce the findings:

0. Set up your Conda environment.
   * `environment.yml` in the root directory
     * This environment was used to run all the code, except for `taskfmri/6_plotting/rema.py`
   * `meta_environment.yml` in the root directory
     * This environment was used to run `taskfmri/6_plotting/rema.py`

1. Convert behavioral data to an easy-to-read format. (For details on the behavioral model, see "PRAD behavioral model" below.)
   * Code in `behavioral`
   * Run:
     * `matlab -batch get_SST_pm_behav`
     * `matlab -batch get_SST_pm_cog`
     * `python get_SST_pm_cog_control_models.py`
   * Then, run `python npz_rip_cog_behav.py`

2. Make brain masks (regions of interest).
   * Code in `image_masks`
   * Run:
     * `python make_dACC.py`
     * `python make_DMN.py`
     * `python make_subcortical_ROIs.py`

3. Create the subject list.
   * Code in `taskfmri/0_subjectlist`
   * Run in the following order:
     1. `python inclusions_1.py`
     2. `python inclusions_1_scanner_info_included_family_member.py`
     3. `python inclusions_control_models.py`
     4. `python sl.py`
   * Outputs main subject list (`nb_4423.csv`) and subsets thereof:
     * Main subject list:
       * `nb_4423.csv`
     * Subjects with proactive trials:
       * `nb_4423-proactive_4137.csv`
       * `nb_4423-go_proactive_4135.csv`
     * $\gamma_1$ and $\theta_1$ subgroups:
       * `nb_4423-gamma1_above_0_1936.csv`
       * `nb_4423-gamma1_below_0_2487.csv`
       * `nb_4423-theta1_above_0_1405.csv`
       * `nb_4423-theta1_below_0_3018.csv`
     * Control models:
       * `nb_4423-pradIR_3478.csv`
       * `nb_4423-pradG_3913.csv`
       * `nb_4423-rvm_3998.csv`

4. Preprocess the fMRI data.
   * Code in `taskfmri/1_preprocess`
   * Run `sbatch im_proc.sh`

5. Make design matrices for (first-level) fMRI general linear models.
   * Code in `taskfmri/2_design`
   * Run `python run_design.py`
   * To make design matrices for control models, run:
     * `python run_design_pradG.py`
     * `python run_design_pradIR.py`
     * `python run_design_rvm.py`

6. Fit the (first-level) fMRI general linear models.
   * Code in `taskfmri/3_individualstats`
   * Run `python run_individualstats.py`
   * Then, possibly, run `python run_individualstats_oom.py`
   * To fit fMRI models for the control models, run:
     * `python run_individualstats_pradG.py`
     * `python run_individualstats_pradIR.py`
     * `python run_individualstats_rvm.py`

7. Aggregate subjects' data.
   * Code in `taskfmri/4_groupstats`
   * Run:
     * `python run_groupstats_one_sample_WB.py`
     * `subject_average_mods.ipynb`
   * To aggregate results for the control models, run:
     * `python run_groupstats_one_sample_WB_pradG.py`
     * `python run_groupstats_one_sample_WB_pradIR.py`
     * `python run_groupstats_one_sample_WB_rvm.py`
   * To aggregate results using the 2 stage random effects meta-analysis, run:
     * `python groupstats_rema.py`

8. Perform analysis using the aggregated (second level) results.
   * Code in `taskfmri/5_more_second_level`
   * Run:
    * `anatomical_nonergodicity.ipynb`
    * `python permutations.py`
    * `python resample.py`
    * `python rsa.py`

9. Plot the results.
   * Code in `taskfmri/6_plotting`
   * Run:
     * `overview.ipynb` (Figs. 1 and 2)
     * `python correlate_betas_WB.py` (Figs. 3, 4, S4, S5)
     * `python ds_WB.py` (Figs. 3, 4, S4, S5, S6) and `python ds_WB_control_models.py` (Figs. S6)
     * `compare_correlations_ds.ipynb` (Figs. 3, 5)
     * `resample.ipynb` (Fig. 8)
     * `rsa.ipynb` (Fig. 6)
     * `subgroups.ipynb` (Fig. 7)
     * `anatomical_nonergodicity.ipynb` (Fig. S3)
     * `python reliability_group.py` (Fig. S7)
     * `python rema.py` (Fig. S8)
     * `python within_subjects_distributions.py` (Fig. S2)

10. Misc.
    * Compute correlations and reliability for PRAD model parameters: `python behavioral/correlations.py`
    * Compute neural reliability: `python taskfmri/6_plotting/reliability_individual.py`


# Behavioral model

The code for the PRAD behavioral model used in this paper can be found in `PRAD_Behavioral_Dynamics`.

0. Install JAGS software.
1. See `StartHere_PRADs.m`.

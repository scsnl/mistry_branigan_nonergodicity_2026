"""Helper functions for aggregation of results (group stats)."""


import sys
from os import system,getenv
from os.path import exists
from time import time,ctime
from datetime import timedelta
import traceback
import warnings
from ast import literal_eval
from functools import partial
from pathlib import Path
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import colormaps
from matplotlib import gridspec
import seaborn as sns

import statsmodels.api as sm
from sklearn.model_selection import ParameterGrid
from nilearn import image
from nilearn import plotting
from nilearn.glm import threshold_stats_img
from nilearn.glm.second_level import SecondLevelModel
from nilearn.image import get_data
from nilearn.datasets import load_mni152_template

from tqdm import tqdm


print = partial(print, flush=True) # Always flush print output.


def timer(pre,post):
    def decorate(foo):
        def call(*args, **kwargs):
            print(f'{pre : ^79}')
            start_time = time()
            result = foo(*args, **kwargs)
            end_time = time()
            msg = f'{post} {str(timedelta(seconds=end_time-start_time))}'
            print(f'{msg : ^79}')
            return result
        return call
    return decorate


def warn_with_traceback(message, category, filename, lineno, 
                        file=None, line=None):
    log = file if hasattr(file,'write') else sys.stderr
    traceback.print_stack(file=log)
    log.write(
        warnings.formatwarning(message, category, filename, lineno, line)
        )


def suppress_warning(name):
    
    # This warning may be produced by SecondLevelModel compute_contrast.
    if name == 'divide_by_zero':
        # Positive_reciprocal in nilearn/glm/_utils.py contains the code 
        # "np.where(X <= 0, 0, 1.0 / X)".
        warnings.filterwarnings(
            "ignore", 
            message="divide by zero encountered in divide")
    
    # This warning may be produced by nilearn.glm.threshold_stats_img or 
    # plotting.view_img.
    if name == 'float_value_exceeds':
        # threshold_stats_img will throw warnings if no results survive 
        # FDR-correction. Also, if no results survive FDR-correction, 
        # everything falls below any plotting.view_img threshold (other than 
        # None) and view_img raises a warning. Passing None to view_img does 
        # not resolve the issue -- then the MNI background image will not be 
        # displayed.
        warnings.filterwarnings(
            "ignore", 
            message="The given float value must not exceed")
    
    # This warning may be produced by plotting.view_img.
    if name == 'partition_ignores_mask':
        # The following warning appears to be harmless as it's also 
        # produced by an official nilearn example 
        # (https://nilearn.github.io/dev/auto_examples/01_plotting/plot_demo_plotting.html).
        warnings.filterwarnings(
            "ignore", 
            message="Warning: 'partition' will ignore the 'mask' of the MaskedArray.")


def get_job(total_models):
    """Allocate model indices to cores assigned to the job."""
    cpu_index = int(getenv('SLURM_ARRAY_TASK_ID'))
    total_cpus = int(getenv('SLURM_ARRAY_TASK_MAX')) + 1
    return [i for i in range(cpu_index, total_models, total_cpus)]


def get_sub_list(sub_list_path):
    sub_list = pd.read_csv(sub_list_path)
    sub_list = sub_list.loc[:,'pid'].to_numpy()
    return sub_list


def get_second_level_model(second_level_models):
    second_level_models = ParameterGrid(literal_eval(second_level_models))
    if getenv('SLURM_ARRAY_TASK_ID') is None:
        print('SLURM_ARRAY_TASK_ID is not set!')
        print('Setting SLURM_ARRAY_TASK_ID=0.')
        second_level_model = second_level_models[0]
    else:
        second_level_model = second_level_models[
            int(getenv('SLURM_ARRAY_TASK_ID'))
        ]
    if 'groups_variable' in second_level_model.keys():
        return (second_level_model['first_level_model_name'], 
                second_level_model['first_level_model_contrast'], 
                second_level_model['groups_variable'])
    if 'cov' in second_level_model.keys():
        return (second_level_model['first_level_model_name'], 
                second_level_model['first_level_model_contrast'], 
                second_level_model['cov'])
    else:
        return (second_level_model['first_level_model_name'], 
                second_level_model['first_level_model_contrast'], 
                None)


def welcome(sub_list_name, sub_list_path, first_level_model_name,
            first_level_model_contrast, cov_names=None, groups_variable=None):
    l_space = 30
    r_space = 49
    print(f"{f'Groupstats starts {ctime()}' : ^{l_space+r_space}}")
    print()
    print(f"{'Subject list name = ' : >{l_space}}"
          f"{sub_list_name : <{r_space}}")
    print(f"{'Subject list path = ' : >{l_space}}"
          f"{sub_list_path[:r_space] : <{r_space}}")
    print(f"{'' : >{l_space}}"
          f"{sub_list_path[r_space:] : <{r_space}}")
    print(f"{'First-level model name = ' : >{l_space}}"
          f"{first_level_model_name : <{r_space}}")
    print((f"{'First-level model contrast = ' : >{l_space}}"
           f"{first_level_model_contrast : <{r_space}}"))
    if cov_names is not None:
        print(f"{'Covariate name = ' : >{l_space}}"
              f"{str(cov_names) : <{r_space}}")
    if groups_variable is not None:
        print(f"{'Groups variable = ' : >{l_space}}"
              f"{groups_variable : <{r_space}}")
    print()
    return


def delete(where):
    if exists(where):
        print(f"{'*** Deleting old results ***' : ^79}")
        system(f'rm -f {where}/*')
    else:
        print(f"{'*** No old results found to delete ***' : ^79}")


def get_rois():

    def S_DMN_SN():
        # Stopping, DMN, Salience Network
        stopping_network = {}
        path = '/oak/stanford/groups/menon/projects/wdcai/Library/ROIs/Cai14Forstmann12/roilist_fullpath.txt'
        with open(path) as f:
            for line in f.readlines():
                stopping_network[line.split('/')[-1][:-5]] = line[:-1]
        dmn = {}
        for name in ['PCC','vmPFC']:
            dmn[name] = f'/oak/stanford/groups/menon/projects/branigan/2023_abcd_glm/data/brain_masks/{name}.nii'
        salience = {}
        salience['dACC'] = ('/oak/stanford/groups/menon/projects/branigan/'
                            '2023_abcd_glm/data/brain_masks/dACC.nii')
        roi_names = []
        roi_masks = []
        for rois in [stopping_network, dmn, salience]:
            for roi in rois:
                mask_path = image.get_data(rois[roi]).astype(bool)
                roi_names.append(roi)
                roi_masks.append(mask_path)
        roi_masks = np.array(roi_masks)
        return {'names':roi_names, 'masks':roi_masks}
    
    def subcortical():
        path = '/oak/stanford/groups/menon/projects/branigan/2023_abcd_glm/data/brain_masks/pauli_2018/ROIs_fullpaths.txt'
        with open(path) as f:
            subcortical = {line.split()[0] : line.split()[1] 
                           for line in f.readlines()}
        roi_names = list(subcortical.keys())
        roi_masks = np.array(
            [image.get_data(mask).astype(bool) 
            for mask in subcortical.values()]
        )
        return {'names':roi_names, 'masks':roi_masks}

    def Shirer_networks():
        roi_names = []
        roi_masks = []
        Shirer = Path('/oak/stanford/groups/menon/scsnlscripts/brainImaging/'
                      'mri/smri/atlases/Shier')
        for network in [p.name for p in Shirer.iterdir() if p.is_dir()]:
            files = [p for p in (Shirer/network).iterdir() if p.is_file()]
            assert len(files) == 1
            mask_path = files[0]
            roi_names.append(network)
            roi_masks.append(image.get_data(mask_path).astype(bool))
        roi_masks = np.array(roi_masks)
        return {'names':roi_names, 'masks':roi_masks}
    
    def Shirer():
        def natural_sort_key(s):
            return [int(text) if text.isdigit() else text.lower() 
                    for text in re.split('([0-9]+)', s)]
        roi_names = []
        roi_masks = []
        Shirer = Path('/oak/stanford/groups/menon/scsnlscripts/brainImaging/'
                      'mri/smri/atlases/Shier')
        for network in [p.name for p in Shirer.iterdir() if p.is_dir()]:
            numbers = [p.name
                       for p in (Shirer/network).iterdir() if p.is_dir()]
            for number in sorted(numbers,key=natural_sort_key):
                files = [p for p in (Shirer/network/number).iterdir() if p.is_file()]
                assert len(files) == 1
                mask_path = files[0]
                roi_names.append(f'{network}_{number}')
                roi_masks.append(image.get_data(mask_path).astype(bool))
        roi_masks = np.array(roi_masks)
        return {'names':roi_names, 'masks':roi_masks}
    
    def Shirer_select(Shirer):
        # Get included betas and ROI names for a subset of the Shirer ROIs 
        # (Shirer select).
        df = pd.read_csv('/oak/stanford/groups/menon/projects/branigan/'
                        '2023_abcd_glm/data/brain_masks/shirer_select/'
                        'Shirer_select.csv',
                        index_col='names')
        roi_order = [
            'lAI','rAI','dACC', # Anterior salience
            'lFEF','rFEF','lSPL','rSPL','lIFJ','rIFJ', # Visuospatial / DAN
            'lMFG','rMFG','lIPL','rIPL','rPreSMA', # ECN
            'mPFC','PCC','lAG','rAG','lRSC','rRSC','Precuneus', # DMN
            'lPI', 'rPI', # Posterior salience
            'lM1','rM1','SMA', # Sensorimotor
        ]
        assert len(roi_order) == df.shape[0]
        roi_names = []
        roi_masks = []
        for roi in roi_order:
            name_numerical = df.loc[roi,'names_numerical']
            roi_idx = np.flatnonzero(
                np.array(Shirer['names'])==name_numerical)
            assert len(roi_idx) == 1
            roi_names.append(roi)
            roi_masks.append(Shirer['masks'][roi_idx[0]])
        roi_masks = np.array(roi_masks)
        return {'names':roi_names, 'masks':roi_masks}

    def Yeo(n):
        bna = get_data('/oak/stanford/groups/menon/scsnlscripts/brainImaging/mri/smri/atlases/brainnetome/BN_Atlas_246_2mm.nii')
        df = pd.read_csv('/oak/stanford/groups/menon/projects/branigan/2023_mds/data/brainnetome_yeo_map/subregion_func_network_Yeo_updated.csv')
        if n==7:
            roi_names = [
                'Visual','Somatomotor','Dorsal_attention','Ventral_attention',
                'Limbic','Frontoparietal','Default',]
        elif n==17:
            roi_names = [
                'VisPeri','VisCent','SomMot-1','SomMot-2','DorsAttn-1',
                'DorsAttn-2','SalVentAttn-1','SalVentAttn-2','Limbic-2',
                'Limbic-1','FPN-1','FPN-2','FPN-3','AudLang','DMN-3','DMN-1',
                'DMN-2',]
        else:
            assert False
        roi_masks = np.array(
            [np.isin(bna,
                     df.loc[df.loc[:,f'Yeo_{n}network']==i,'Label'].tolist()) 
            for i in range(1,n+1)]
        )
        return {'names':roi_names, 'masks':roi_masks}

    rois = {}
    rois['S_DMN_SN'] = S_DMN_SN()
    rois['subcortical'] = subcortical()
    rois['Shirer_networks'] = Shirer_networks()
    rois['Shirer'] = Shirer()
    rois['Shirer_select'] = Shirer_select(rois['Shirer'])
    rois['Yeo7'] = Yeo(7)
    rois['Yeo17'] = Yeo(17)
    
    return rois


@timer('*** Getting included betas ***','Getting betas took')
def get_betas(sub_list, first_level_model_name, first_level_model_contrast):
    
    rois = get_rois()

    # Get included subjects, and included betas and ROI names for the first
    # three ROI sets.
    included_subs = []
    betas = {}
    for sub in sub_list:
        path = f'/scratch/users/branigan/2023_abcd_glm/results/taskfmri/participants/{sub}/visit1/session1/{first_level_model_name}'
        rois_path = f'{path}/rois_{first_level_model_contrast}_1and2.npz'
        if exists(rois_path):
            included_subs.append(sub)
            file = np.load(rois_path)
            for rois_name in file.files:
                if rois_name in betas:
                    betas[rois_name].append(file[rois_name])
                else:
                    betas[rois_name] = [file[rois_name]]
    included_betas = {key : np.array(value) for key,value in betas.items()}
    roi_names = {roi_set:rois[roi_set]['names'] for roi_set in betas}

    return included_subs, included_betas, roi_names


@timer('*** Getting included whole brain betas ***','Getting betas took')
def get_betas_WB(sub_list, first_level_model_name, first_level_model_contrast, runs):
    included_subs = []
    included_betas = []
    for sub in sub_list:
        path = f'/scratch/users/branigan/2023_abcd_glm/results/taskfmri/participants/{sub}/visit1/session1/{first_level_model_name}'
        betas_path = f"{path}/con_{first_level_model_contrast}_{'and'.join(runs)}.nii"
        if exists(betas_path):
            included_subs.append(sub)
            included_betas.append(get_data(betas_path))
    return included_subs, np.array(included_betas)


def get_betas_vars_WB(sub_list, first_level_model_name, first_level_model_contrast, runs=['1','2']):
    included_subs = []
    included_betas = []
    included_vars = []
    for sub in tqdm(sub_list):
        path = f'/scratch/users/branigan/2023_abcd_glm/results/taskfmri/participants/{sub}/visit1/session1/{first_level_model_name}'
        betas_path = f"{path}/con_{first_level_model_contrast}_{'and'.join(runs)}.nii"
        vars_path = f"{path}/con_{first_level_model_contrast}_{'and'.join(runs)}_variance.nii"
        if exists(betas_path):
            assert exists(vars_path)
            included_subs.append(sub)
            included_betas.append(get_data(betas_path))
            included_vars.append(get_data(vars_path))
    return included_subs, np.array(included_betas), np.array(included_vars)


def get_mri_info():
    mri_info = pd.read_csv('/oak/stanford/groups/menon/rawdata/public_BIDS/ABCD/5.1-tabulated-data/core/imaging/mri_y_adm_info.csv')
    mri_info.loc[:,'src_subject_id'] = mri_info.loc[:,'src_subject_id'].str.replace('NDAR_INV','NDARINV')
    mri_info = mri_info.set_index(['src_subject_id','eventname'])
    mri_info = mri_info.xs('baseline_year_1_arm_1',level=1)
    return mri_info

    
def get_cov_value(sub_list, cov_name):
    """Get covariate for a subject list."""

    # iSSRT:
    if cov_name == 'iSSRT':
        df = pd.read_csv('/oak/stanford/groups/menon/projects/percym/'
                         '2020_ABCD_SST/data/conventional_ssrt_abcd.csv')
        df = df.set_index('ID')
        iSSRT = df.loc[sub_list,'iSSRT']
        return iSSRT
    
    # Baseline proactivity:
    if cov_name == 'cvar':
        df = pd.read_csv('/oak/stanford/groups/menon/projects/percym/'
                         '2020_ABCD_SST/results/sstABCD_parameters.csv')
        df = df.set_index('ID')
        cvar = df.loc[sub_list,'cvar-baseline']
        return cvar
    
    # Mu:
    if cov_name == 'mu':
        df = pd.read_csv('/oak/stanford/groups/menon/projects/percym/'
                         '2020_ABCD_SST/results/sstABCD_parameters.csv')
        df = df.set_index('ID')
        mu = df.loc[sub_list,'mu-decay']
        return mu
    
    if cov_name == 'factor_1':
        df = pd.read_csv('/oak/stanford/groups/menon/projects/percym/'
                         '2020_ABCD_SST/results/factorscores3.csv')
        df = df.set_index('Var1')
        factor_1 = df.loc[sub_list,'f1']
        return factor_1
    
    if cov_name == 'factor_2':
        df = pd.read_csv('/oak/stanford/groups/menon/projects/percym/'
                         '2020_ABCD_SST/results/factorscores3.csv')
        df = df.set_index('Var1')
        factor_2 = df.loc[sub_list,'f2']
        return factor_2
    
    if cov_name == 'factor_3':
        df = pd.read_csv('/oak/stanford/groups/menon/projects/percym/'
                         '2020_ABCD_SST/results/factorscores3.csv')
        df = df.set_index('Var1')
        factor_3 = df.loc[sub_list,'f3']
        return factor_3
    
    path = ('/oak/stanford/groups/menon/projects/branigan/2023_abcd_glm/data/'
            'behavior')
    
    # Probability of proactive state, sd, averaged over all trials:
    if cov_name == 'sd':
        sd_all = np.load(f'{path}/sd.npz')
        sd = np.array([np.mean(sd_all[sub]) for sub in sub_list])
        return sd
    
    # Drift rate, absolute value of delta, averaged over all trials:
    if cov_name == 'drift':
        delta_all = np.load(f'{path}/delta.npz')
        drift = np.array(
            [np.mean(np.abs(delta_all[sub])) for sub in sub_list])
        return drift
    
    # Anticipated SSD given proactive state, tauG, averaged over all proactive
    # trials:
    if cov_name == 'tauG':
        sd_all = np.load(f'{path}/sd.npz')
        tauG_all = np.load(f'{path}/tauG.npz')
        tauG = []
        for sub in sub_list:
            proactive = sd_all[sub] > 0.5
            tauG.append(np.mean(proactive * tauG_all[sub]))
        tauG = np.array(tauG)
        return tauG

    stop = np.load(f'{path}/stop.npz')
    lr = np.load(f'{path}/LR.npz')
    ssd = np.load(f'{path}/ssdM.npz')
    rt = np.load(f'{path}/rt.npz')
    true_stop = { 
        sub : 
        ( (stop[sub]) & (np.isnan(lr[sub])) ) 
        | ( stop[sub] & (~np.isnan(lr[sub])) & (~(rt[sub]<ssd[sub])) ) 
        for sub in sub_list
    }
    response_go = {
        sub : (~stop[sub]) & (~np.isnan(lr[sub])) for sub in sub_list
    }

    # Anticipated stopping probability, betaS, averaged over true stop trials:
    if cov_name == 'betaS':
        betaS_all = np.load(f'{path}/betaS.npz')
        betaS = np.array(
            [np.mean(betaS_all[sub],where=true_stop[sub]) for sub in sub_list])
        return betaS
    
    # SSRT from stProc averaged over true stop trials:
    if cov_name == 'SSRT':
        ssrt_all = np.load(f'{path}/stProc.npz')
        ssd_all = np.load(f'{path}/ssdM.npz')
        ssrt = np.array(
            [np.mean(ssrt_all[sub] - ssd_all[sub], where=true_stop[sub]) 
             for sub in sub_list])
        return ssrt

    if cov_name == 'rg_rt':
        rg_rt = np.array(
            [np.mean(rt[sub], where=response_go[sub]) for sub in sub_list]
        )
        return rg_rt
    
    assert False, "Covariate name not found."


@timer('*** Fitting GLM for each ROI ***','Fitting took')
def fit_beta_maps_rois(beta_maps_rois, design_matrix):
    glm = (
        [sm.OLS(beta_maps_rois[:,roi_idx], design_matrix).fit() 
         for roi_idx in range(beta_maps_rois.shape[1])]
    )
    return glm


@timer('*** Fitting GLM for each (masked in) voxel ***','Fitting took')
def fit_beta_maps_img(beta_maps_img, design_matrix):
    glm = SecondLevelModel(
        mask_img=('/oak/stanford/groups/menon/projects/branigan/2023_abcd_glm/'
                  'data/brain_masks/MNI152_T1_2mm_brain_mask.nii'), 
        n_jobs=-1
    )
    glm.fit(beta_maps_img, design_matrix=design_matrix)    
    return glm


def get_img_contrasts(second_level_model_contrasts, glm_img):
    img_contrasts = {}
    for second_level_model_contrast in second_level_model_contrasts:
        with warnings.catch_warnings():
            suppress_warning('divide_by_zero')
            img_contrasts[f'{second_level_model_contrast}_t'] = (
                glm_img.compute_contrast(
                    second_level_contrast=second_level_model_contrast, 
                    output_type='all'
                )
            )
    return img_contrasts


@timer('*** Saving ROI-wise results ***','Saving took')
def save_glm_rois(save_me, to, y_label, roi_names, plot_type='bar'):

    def plot(ax, title, results, roi_names, color, plot_type):
        if plot_type == 'bar':
            for i in range(len(roi_names)):
                ax.bar(i, results[i], color=color)
        elif plot_type == 'violin':
            sns.violinplot(data=results, color=color, ax=ax)
            ax.axhline(y=0, color='red')
        else:
            assert False, "plot_type must be one of 'bar', 'violin'."
        ax.set_xticks(np.arange(len(roi_names)), roi_names, fontsize=16)
        ax.tick_params(axis='x', labelrotation=-45)
        ax.tick_params(axis='y', labelsize=16)
        ax.set_title(title, fontsize=24)

    for name in save_me:

        results = save_me[name]
        gs = gridspec.GridSpec(2, 3, width_ratios=[8,2,7], 
                               left=0.13, right=0.99,
                               bottom=0.06, top=0.94,
                               hspace=0.4, wspace=0.35)
        fig = plt.figure(figsize=(10,9))
        t20 = colormaps['tab20']
        plot(fig.add_subplot(gs[0,0]), 'Stopping network', 
             results[:8], roi_names[:8], t20(0.05), plot_type)
        plot(fig.add_subplot(gs[0,1],sharey=fig.axes[0]), 'DMN',
             results[8:10], roi_names[8:10], t20(0.15), plot_type)
        plot(fig.add_subplot(gs[0,2],sharey=fig.axes[0]), 'Salience network',
             results[10:17], roi_names[10:17], t20(0.25), plot_type)
        plot(fig.add_subplot(gs[1,:],sharey=fig.axes[0]), 'Subcortical',
             results[17:], roi_names[17:], t20(0.35), plot_type)
        fig.supylabel(y_label, x=0.01, fontsize=24)
        fig.savefig(f'{to}/{name}.png', dpi=600)
        plt.close()


@timer('*** Saving voxelwise results ***', 'Saving took')
def save_glm_img(second_level_model_contrasts, to, n):
    """
    For a voxelwise-fit second-level-model GLM, save the regression 
    coefficients and corresponding t-values and z-values (and their negations). 
    Then save the thresholded t/z-map using FDR-correction with alpha=1/10,000 
    (and its negation).   
    """

    for second_level_model_contrast in second_level_model_contrasts:

        maps = second_level_model_contrasts[second_level_model_contrast]
        maps['effect_size'].to_filename(
            f'{to}/{second_level_model_contrast}_con.nii')
        maps['stat'].to_filename(
            f'{to}/{second_level_model_contrast}_t.nii')
        maps['z_score'].to_filename(
            f'{to}/{second_level_model_contrast}_z.nii')
        image.math_img(
            "-img", 
            img=maps['effect_size']
        ).to_filename(f'{to}/{second_level_model_contrast}_-con.nii')
        image.math_img(
            "-img", 
            img=maps['stat']
        ).to_filename(f'{to}/{second_level_model_contrast}_-t.nii')
        image.math_img(
            "-img", 
            img=maps['z_score']
        ).to_filename(f'{to}/{second_level_model_contrast}_-z.nii')

        with warnings.catch_warnings():
            suppress_warning('float_value_exceeds')
            suppress_warning('partition_ignores_mask')
            plotting.view_img(
                maps['z_score'],
                bg_img=load_mni152_template(resolution=1),
                resampling_interpolation='continuous',
                cut_coords=[0,0,0],
                title=f'n={n}'
            ).save_as_html(
                f'{to}/{second_level_model_contrast}_z.html')

        with warnings.catch_warnings():
            suppress_warning('float_value_exceeds')
            thresholded_zmap, _ = threshold_stats_img(maps['z_score'], 
                                                      alpha=1e-4,
                                                      height_control='fdr')
        with warnings.catch_warnings():
            suppress_warning('float_value_exceeds')
            suppress_warning('partition_ignores_mask')
            plotting.view_img(
                thresholded_zmap,
                bg_img=load_mni152_template(resolution=1),
                resampling_interpolation='continuous',
                cut_coords=[0,0,0],
                title=f'n={n}'
            ).save_as_html(
                f'{to}/{second_level_model_contrast}_fdr_z.html')
        thresholded_zmap.to_filename(
            f'{to}/{second_level_model_contrast}_fdr_z.nii')
        image.math_img(
            "-img", 
            img=thresholded_zmap
        ).to_filename(f'{to}/{second_level_model_contrast}_-fdr_z.nii')


def goodbye():
    print(f"\n{f'Groupstats succesfully finishes {ctime()}' : ^79}")

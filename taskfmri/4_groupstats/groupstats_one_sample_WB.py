"""Aggregate first-level fMRI GLM results.

Apply a brain mask, remove any scanner effects, and save the resulting 
regression coefficients and their Cohen's d's at the level of the whole brain 
and in networks and regions of interest.
"""


import sys
import warnings
from ast import literal_eval
from os import system
from pathlib import Path

import numpy as np
from nilearn.image import new_img_like,load_img,get_data
from sklearn.model_selection import ParameterGrid
from tqdm import tqdm

from groupstats import (
    warn_with_traceback, get_job, get_sub_list, welcome, get_betas_WB, 
    get_rois, get_mri_info, timer
)


def groupstats_one_sample_WB(sub_list_name, sub_list_path, 
                          second_level_model, start_time):
    model = OneSampleWB(sub_list_name, sub_list_path, 
                      second_level_model, start_time)
    model.welcome()
    for runs in [['1'],['2'],['1','2']]:
        incl_subs, incl_betas = model.get_data(runs)
        results_where = model.get_results_where(runs)
        incl_betas = model.mask_data(incl_betas)
        incl_betas = model.regress_out_scanner(incl_subs, incl_betas, results_where)
        ds = model.compute_ds(incl_betas)
        model.save(incl_subs, incl_betas, ds, results_where)


class OneSampleWB:
    """Save whole brain and ROI-level results on first-level model betas."""

    def __init__(self, sub_list_name, sub_list_path, 
                 second_level_model, start_time):
        self.sub_list_name = sub_list_name
        self.sub_list_path = sub_list_path
        self.sub_list = get_sub_list(sub_list_path)
        self.first_level_model_name = (
            second_level_model['first_level_model_name'])
        self.first_level_model_contrast = (
            second_level_model['first_level_model_contrast'])
        self.where = Path(
            '/oak/stanford/groups/menon/projects/branigan/2023_abcd_glm/'
            f'results/taskfmri/groupstats/{start_time}/{self.sub_list_name}/'
            f'{self.first_level_model_name}/{self.first_level_model_contrast}'
        )
        self.EPI = load_img('/oak/stanford/groups/menon/toolboxes/spm12/toolbox/OldNorm/EPI.nii')
        self.mask = '/oak/stanford/groups/menon/projects/branigan/2023_abcd_glm/data/brain_masks/MNI152_T1_2mm_brain_mask.nii'
    
    def welcome(self):
        welcome(self.sub_list_name, self.sub_list_path, 
                self.first_level_model_name, self.first_level_model_contrast)

    def get_data(self, runs):
        incl_subs, incl_betas = get_betas_WB(
            self.sub_list, self.first_level_model_name,
            self.first_level_model_contrast, runs)
        return incl_subs, incl_betas

    def get_results_where(self, runs):
        if runs==['1','2']:
            return self.where
        if runs in [['1'],['2']]:
            return self.where / runs[0]
        assert False

    def mask_data(self, incl_betas):
        for sub_idx in range(incl_betas.shape[0]):
            incl_betas[sub_idx][get_data(self.mask)==0] = 0
        return incl_betas

    @timer('*** Regressing ***','Regressing took')
    def regress_out_scanner(self, incl_subs, incl_betas, results_where):
        system(f'mkdir -p {results_where}/SecondLevel')
        grand_mean = np.mean(incl_betas,axis=0)
        mri_info = get_mri_info()
        mri_info = mri_info.loc[incl_subs,'mri_info_deviceserialnumber']
        for device in mri_info.unique():
            device_mean = np.mean(incl_betas[mri_info==device],axis=0)
            # Remove device (scanner) effect (device mean - grand mean)
            device_effect = device_mean - grand_mean
            incl_betas[mri_info==device] = incl_betas[mri_info==device] - device_effect
            # Save device (scanner) effect.
            new_img_like(self.EPI,device_effect).to_filename(results_where/'SecondLevel'/f'{device}.nii')
        return incl_betas

    @timer('*** Computing ds ***','Computing ds took')
    def compute_ds(self, incl_betas):
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore",message="invalid value encountered in divide")
            return np.mean(incl_betas,axis=0) / np.std(incl_betas,ddof=1,axis=0)
    
    @timer('*** Saving ***','Saving took')
    def save(self, incl_subs, incl_betas, ds, results_where):
        system(f'mkdir -p {results_where}')
        # Save whole-brain results.
        np.save(results_where/'results-whole_brain-incl_subs.npy', incl_subs)
        np.save(results_where/'results-whole_brain-betas.npy', incl_betas)
        np.save(results_where/'results-whole_brain-ds.npy', ds)
        new_img_like(self.EPI, ds).to_filename(results_where/'ds.nii')
        # Save results in ROIs.
        rois = get_rois()
        for roi_set in rois:
            masks = rois[roi_set]['masks']
            betas = []
            for roi_idx in range(masks.shape[0]):
                betas.append(np.mean(incl_betas,axis=(1,2,3),where=masks[roi_idx]))
            betas = np.array(betas).T
            np.savez(
                results_where/f'results-{roi_set}.npz',
                incl_subs=incl_subs,
                roi_names=rois[roi_set]['names'],
                betas=betas,
                ds=betas.mean(axis=0)/betas.std(ddof=1,axis=0))


if __name__ == '__main__':
    warnings.showwarning = warn_with_traceback
    second_level_models = ParameterGrid(literal_eval(sys.argv[3]))
    for job in tqdm(get_job(len(second_level_models)), file=sys.stdout):
        groupstats_one_sample_WB(sys.argv[1], sys.argv[2], 
                              second_level_models[job], sys.argv[4])

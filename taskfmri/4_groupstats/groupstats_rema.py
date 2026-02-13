"""Aggregate first-level fMRI GLM results for 2 stage random effects 
metaanalysis.

Unlike other groupstats, this also saves the variance of each subject's 
regression coefficients.
"""


from groupstats import get_sub_list, get_betas_vars_WB

import sys
from pathlib import Path
from shutil import copy
import numpy as np

sys.path.append(str([p for p in Path(__file__).resolve().parents if p.name=='scripts'][0]))
from paths import RESULTS_GROUPSTATS_DIR


GROUPSTATS_DATE = '2025_11_19'
SCRATCH = Path('/scratch/users/branigan/2023_abcd_glm/results/taskfmri/groupstats')


def collect(sub_list_name, model, contrast):
    save_to = RESULTS_GROUPSTATS_DIR / GROUPSTATS_DATE / sub_list_name / model / contrast
    save_to.mkdir(exist_ok=True, parents=True)
    sub_list = get_sub_list(f'/oak/stanford/groups/menon/projects/branigan/2023_abcd_glm/data/subjectlist/{sub_list_name}.csv')
    subs, betas, variances = get_betas_vars_WB(sub_list, model, contrast)
    if contrast=='tauG_s':
        assert len(subs)==4137
    else:
        assert len(subs)==4423
    np.save(save_to/'results-whole_brain-incl_subs.npy', subs)
    np.save(save_to/'results-whole_brain-betas.npy', betas)
    np.save(save_to/'results-whole_brain-vars.npy', variances)


def copy_to_scratch(sub_list_name, model, contrast):
    """Copy to $SCRATCH for faster reads."""
    save_to = RESULTS_GROUPSTATS_DIR / GROUPSTATS_DATE / sub_list_name / model / contrast
    copy_to = SCRATCH / GROUPSTATS_DATE / sub_list_name / model / contrast
    copy_to.mkdir(exist_ok=True, parents=True)
    copy(save_to/'results-whole_brain-betas.npy', copy_to/'results-whole_brain-betas.npy')
    copy(save_to/'results-whole_brain-vars.npy', copy_to/'results-whole_brain-vars.npy')


def preprocess(sub_list_name, model, contrast):
    """Drop voxels with zero standard error squared of betas."""
    copy_to = SCRATCH / GROUPSTATS_DATE / sub_list_name / model / contrast
    y = np.load(copy_to/'results-whole_brain-betas.npy')
    v = np.load(copy_to/'results-whole_brain-vars.npy')
    y_mat = y.reshape(y.shape[0], -1)
    v_mat = v.reshape(v.shape[0], -1)
    voxel_bad = (v_mat==0).any(axis=0)
    y_mat = y_mat[:, ~voxel_bad]
    v_mat = v_mat[:, ~voxel_bad]
    np.save(copy_to/'y_mat.npy', y_mat)
    np.save(copy_to/'v_mat.npy', v_mat)


def main():
    sub_list_name = 'nb_4423'
    for model, contrast in [
        ('g_s-rg_rt_s','rg_rt_s'),
        ('g_s-ts_ssrt_s','ts_ssrt_s'),
        ('g_s-sd_s','sd_s'),
        ('g_s-tauG_s','tauG_s'),
    ]:
        collect(sub_list_name, model, contrast)
        copy_to_scratch(sub_list_name, model, contrast)
        preprocess(sub_list_name, model, contrast)


if __name__=='__main__':
    main()

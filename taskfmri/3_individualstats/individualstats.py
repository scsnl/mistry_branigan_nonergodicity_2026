"""Run first-level fMRI GLMs (individual stats) for a subject list and 
first-level model names.
"""


import sys
import traceback
import warnings
from os.path import exists
from os import system
from ast import literal_eval
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm
from nilearn import image
from nilearn.glm.first_level import FirstLevelModel

sys.path.append(str([p for p in Path(__file__).resolve().parents if p.name=='scripts'][0]))
from paths import SCRIPTS_DIR
sys.path.append(str(SCRIPTS_DIR/'taskfmri'/'4_groupstats'))
sys.path.append(str(SCRIPTS_DIR/'utilities'))
from groupstats import get_rois
from parallel import get_job


TR = 0.8


def individualstats(sub_list_path, first_level_models):
    """Run individual stats for some models and subjects."""
    subs = pd.read_csv(sub_list_path).loc[:,'pid']
    job = get_job(subs.shape[0])
    first_level_models = literal_eval(first_level_models)
    for i in tqdm(job, file=sys.stdout):
        sub = subs[i]
        print(f' Running individual stats for {sub}...')
        for first_level_model in first_level_models:
            model_name = first_level_model['first_level_model_name'][0]
            model_contrasts = first_level_model['first_level_model_contrast']
            print(model_name)
            delete(sub, model_name) 
            for runs in [['1'],['2'],['1','2']]:
                while True:
                    try:
                        first_level_glm = fit_first_level_glm(sub, model_name, runs)
                        break
                    except np.linalg.LinAlgError:
                        # SVD will fail in an apparently nondeterministic way
                        # for a very small number of subjects.
                        continue
                save(sub, first_level_glm, model_contrasts, model_name, runs)


def fit_first_level_glm(sub, model_name, runs):
    where = f'/scratch/users/branigan/ABCD/{sub}/visit1/session1/fmri'
    # FirstLevelModel automatically computes a mask for each subject. Voxels
    # falling outside of the mask get assigned regression coefficients of 0.
    first_level_glm = FirstLevelModel(t_r=TR,n_jobs=-1,hrf_model=None) # HRF is convolved with at the design stage
    # Fit the first level model!
    with warnings.catch_warnings():
        suppress_warning('mean_values_0')
        run_imgs = [f'{where}/sst_run-0{run}/process/6swI.nii' for run in runs]
        design_matrices = [pd.read_csv(f'{where}/sst_run-0{run}/design_matrices/{model_name}.csv') for run in runs]
        first_level_glm.fit(run_imgs, design_matrices=design_matrices)
    return first_level_glm


def delete(sub, model_name):
    """Delete the old model results."""
    to = ('/scratch/users/branigan/2023_abcd_glm/'
          f'results/taskfmri/participants/{sub}/visit1/session1/{model_name}')
    if exists(to):
        system(f'rm -f {to}/*')
    else:
        system(f'mkdir -p {to}')


def save(sub, first_level_glm, contrasts, model_name, runs):
    """Save the regression coefficients and their means over the ROIs."""
    to = ('/scratch/users/branigan/2023_abcd_glm/'
          f'results/taskfmri/participants/{sub}/visit1/session1/{model_name}')
    rois = get_rois()
    for contrast in contrasts:
        # The contrast may not exist for both runs for a subject (e.g., the
        # contrast involves a proactive trial indicator and the subject has no
        # proactive trials for one run.)
        try:
            # Fixed effects are automatically computed here. The method is the
            # same as nilearn.glm.compute_fixed_effects with default params.
            betas = first_level_glm.compute_contrast(
                len(runs)*[contrast], output_type='effect_size')
            betas_variance = first_level_glm.compute_contrast(
                len(runs)*[contrast], output_type='effect_variance')
        except ValueError:
            continue
        betas.to_filename(f"{to}/con_{contrast}_{'and'.join(runs)}.nii")
        betas_variance.to_filename(f"{to}/con_{contrast}_{'and'.join(runs)}_variance.nii")
        save_this = {
            roi_set:
                np.mean(
                    np.repeat(
                        image.get_data(betas)[None],
                        rois[roi_set]['masks'].shape[0],
                        axis=0
                    ),
                    where=rois[roi_set]['masks'],
                    axis=(1,2,3)
                )
            for roi_set in rois
        }
        np.savez(f"{to}/rois_{contrast}_{'and'.join(runs)}.npz", **save_this)


def warn_with_traceback(message, category, filename, lineno,
                        file=None, line=None):
    log = file if hasattr(file,'write') else sys.stderr
    traceback.print_stack(file=log)
    log.write(
        warnings.formatwarning(message, category, filename, lineno, line)
        )


def suppress_warning(name):

    # These warnings may be produced by the script (exactly where is unclear).
    if name == 'worker_stopped':
        # This appears benign, python seems to recover gracefully with output
        # unaffected.
        warnings.filterwarnings(
            'ignore',
            message=('A worker stopped while some jobs were given to the '
            'executor. This can be caused by a too short worker timeout '
            'or by a memory leak.'))

    # These warnings may be produced by FirstLevelModel generate_report.
    if name == 'one_contrast_given':
        # first_level_glm.compute_contrast produces a warning when one contrast
        # is given and there are multiple runs. However, when compute_contrast
        # is called by first_level_glm.generate_report, there appears to be no
        # way to give contrasts for multiple runs if the design matrices
        # contain different numbers of columns.
        warnings.filterwarnings(
            'ignore', 
            message='One contrast given, assuming it for all')
    if name == 'no_clusters':
        # generate_report produces this warning when nothing survives its 
        # significance testing after multiple comparisons correction.
        warnings.filterwarnings(
            'ignore', 
            message='Attention: No clusters with stat higher than')
    if name == 'float_value_exceeds':
        # generate_report produces this warning when nothing survives its 
        # significance testing after multiple comparisons correction.
        warnings.filterwarnings(
            'ignore', 
            message='The given float value must not exceed')
    if name == 'empty_mask':
        # It is not entirely clear what causes this issue, but it appears rare.
        warnings.filterwarnings(
            'ignore', 
            message='empty mask')

    # This warning may be produced by FirstLevelModel fit.
    if name == 'mean_values_0':
        # By default, first_level_glm does scaling on the brain signals to make
        # them percent of change from baseline, for each voxel. When those 
        # signals after masking have mean zero, that scaling is not possible. 
        # However, this does not seem to affect the GLM fitting for our 
        # purposes (see mean_scaling in 
        # nilearn/glm/first_level/first_level.py). In fact, it's not clear why
        # the signals are scaled in this way by default. 
        warnings.filterwarnings("ignore", message='Mean values of 0 observed.')


if __name__ == '__main__':
    print = partial(print, flush=True) # Always flush print output
    warnings.showwarning = warn_with_traceback
    suppress_warning('worker_stopped')
    individualstats(sys.argv[1], sys.argv[2])

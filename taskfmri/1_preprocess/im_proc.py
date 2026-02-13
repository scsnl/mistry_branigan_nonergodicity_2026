"""Perform fMRI preprocessing."""


import pandas as pd
from nilearn import image

from os import system
from os.path import exists
from tqdm import tqdm

import sys
from pathlib import Path
sys.path.append(str([p for p in Path(__file__).resolve().parents if p.name=='scripts'][0]))
from paths import SCRIPTS_DIR
sys.path.append(str(SCRIPTS_DIR/'taskfmri'/'2_design'))
sys.path.append(str(SCRIPTS_DIR/'utilities'))
from design import get_vols_to_censor
from parallel import get_job


# Subject list:
SUB_LIST_PATH = '/oak/stanford/groups/menon/projects/branigan/2023_abcd_glm/data/subjectlist/nb_4423.csv'
# Location of data to be processed:
ABCD_PATH = '/oak/stanford/groups/menon/rawdata/public_BIDS/ABCD/4.0-imaging-SST/fmriresults01/abcd-mproc-release4'
# Where to save processed data results:
TO = '/scratch/users/branigan/ABCD'
# EPI template location for spatial normalization:
EPI_T = '/oak/stanford/groups/menon/toolboxes/spm12/toolbox/OldNorm/EPI.nii'


def process(sub):
    """
    For this subject and for their two SST runs, to scratch save censored 
    functional (I.nii), its mean (meanI.nii), matrix of spatial normalization 
    with EPI template (affine.mat), censored and normalized functional 
    (wI.nii), censored, normalized, and smoothed functional (swI.nii), and 
    censored movement stats with header and index removed (rp_I.txt).
    """

    print(f'Processing {sub}...')
    censor_vols = get_vols_to_censor(sub)

    for run in range(2):

        from_here = f'{ABCD_PATH}/sub-{sub}/ses-baselineYear1Arm1/func'
        to_here = f'{TO}/{sub}/visit1/session1/fmri/sst_run-0{run+1}/process'
        if not exists(to_here):
            system(f'mkdir -p {to_here}')

        # Load.
        try:
            func = image.load_img(
                f'{from_here}/sub-{sub}_ses-baselineYear1Arm1_'
                f'task-sst_run-0{run+1}_bold.nii')
        except ValueError:
            func = image.load_img(
                f'{from_here}/sub-{sub}_ses-baselineYear1Arm1_'
                f'task-sst_run-0{run+1}_bold.nii.gz')

        # Censor.
        func = image.index_img(func, range(censor_vols, func.shape[3]))
        func.to_filename(f'{to_here}/I.nii')
        image.mean_img(func).to_filename(f'{to_here}/meanI.nii')

        # Normalize.
        exit_code = system(
            f'flirt -in {to_here}/meanI.nii -ref {EPI_T}'
            f' -omat {to_here}/affine.mat')
        if exit_code != 0:
            assert False, f'Exit code for norm step 1 was {exit_code}!'
        exit_code = system(
            f'flirt -in {to_here}/I.nii -ref {EPI_T} -applyxfm'
            f' -init {to_here}/affine.mat -out {to_here}/wI.nii')
        if exit_code != 0:
            assert False, f'Exit code for norm step 2 was {exit_code}!'

        # Smooth, with 2 and 6 mm kernels.
        func = image.load_img(f'{to_here}/wI.nii')
        image.smooth_img(func, 2).to_filename(f'{to_here}/2swI.nii')
        image.smooth_img(func, 6).to_filename(f'{to_here}/6swI.nii')

        # Trim movement stats.
        motion = pd.read_table(
            f'{from_here}/sub-{sub}_ses-baselineYear1Arm1_'
            f'task-sst_run-0{run+1}_motion.tsv',
            sep='\t', 
            index_col='t_indx').iloc[censor_vols:]
        motion.to_csv(f'{to_here}/rp_I.txt', header=False, index=False)


def main():

    subs = pd.read_csv(SUB_LIST_PATH).loc[:,'pid'].to_numpy()
    job = get_job(subs.shape[0])
    for i in tqdm(job,file=sys.stdout):
        process(subs[i])           


if __name__ == '__main__':
    main()

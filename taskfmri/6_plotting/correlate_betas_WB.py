"""Correlate whole brain betas with model parameters / modulators. Results
are saved as .nii's, .npy's, and surface renderings.
"""


import sys
import subprocess
import warnings

import numpy as np
import pandas as pd
from nilearn.image import new_img_like,load_img
from tqdm import tqdm

sys.path.append(__file__[:__file__.find('scripts')+7])
from paths import (
    RESULTS_GROUPSTATS_DIR,SCRIPTS_UTILS_DIR,JOBS_DIR,DATA_SL_DIR,
    SCRIPTS_GROUPSTATS_DIR,SCRIPTS_PLOTTING_DIR,RESULTS_PLOTTING_DIR)
sys.path.append(str(SCRIPTS_UTILS_DIR))
sys.path.append(str(SCRIPTS_GROUPSTATS_DIR))
sys.path.append(str(SCRIPTS_PLOTTING_DIR))
from submit import sbmit
from groupstats import get_cov_value
from ds_WB import plot


# Results to plot:
RESULTS = [

    dict(model='all',contrast='correct_stop-correct_go',cov='rg_rt',sl_name='nb_4423'),
    dict(model='all',contrast='correct_stop-correct_go',cov='SSRT',sl_name='nb_4423'),
    dict(model='all',contrast='correct_stop-correct_go',cov='tauG',sl_name='nb_4423-proactive_4137'),
    dict(model='all',contrast='correct_stop-correct_go',cov='sd',sl_name='nb_4423'),

    dict(model='all',contrast='incorrect_stop-correct_go',cov='rg_rt',sl_name='nb_4423'),
    dict(model='all',contrast='incorrect_stop-correct_go',cov='SSRT',sl_name='nb_4423'),
    dict(model='all',contrast='incorrect_stop-correct_go',cov='tauG',sl_name='nb_4423-proactive_4137'),
    dict(model='all',contrast='incorrect_stop-correct_go',cov='sd',sl_name='nb_4423'),

    dict(model='all',contrast='incorrect_stop-correct_stop',cov='rg_rt',sl_name='nb_4423'),
    dict(model='all',contrast='incorrect_stop-correct_stop',cov='SSRT',sl_name='nb_4423'),
    dict(model='all',contrast='incorrect_stop-correct_stop',cov='tauG',sl_name='nb_4423-proactive_4137'),
    dict(model='all',contrast='incorrect_stop-correct_stop',cov='sd',sl_name='nb_4423'),

    dict(model='g_s',contrast='go',cov='rg_rt',sl_name='nb_4423'),
    dict(model='g_s',contrast='stop',cov='SSRT',sl_name='nb_4423'),
    dict(model='task',contrast='task',cov='tauG',sl_name='nb_4423-proactive_4137'),
    dict(model='task',contrast='task',cov='sd',sl_name='nb_4423'),
    
]
# Check groupstats!
GROUPSTATS_DATE = '2025_07_26'
GROUPSTATS_DIR = RESULTS_GROUPSTATS_DIR/GROUPSTATS_DATE/'nb_4423'
TO = RESULTS_PLOTTING_DIR/'correlate_betas_WB'
EPI = load_img('/oak/stanford/groups/menon/toolboxes/spm12/toolbox/OldNorm/EPI.nii')


def get_rs(betas,incl_subs,mod,sub_list):
    assert np.isin(sub_list,incl_subs).all()
    use_subs_mask = np.isin(incl_subs,sub_list)
    use_subs = incl_subs[use_subs_mask]
    assert np.isin(use_subs,sub_list).all() and np.isin(sub_list,use_subs).all()
    rs = np.zeros((betas.shape[1],betas.shape[2],betas.shape[3]))
    cov = get_cov_value(use_subs,mod)
    for x_idx in range(betas.shape[1]):
        for y_idx in range(betas.shape[2]):
            for z_idx in range(betas.shape[3]):
                with warnings.catch_warnings():
                    warnings.filterwarnings(
                        "ignore",
                        message="invalid value encountered in divide")
                    rs[x_idx,y_idx,z_idx] = np.corrcoef(
                        betas[use_subs_mask,x_idx,y_idx,z_idx],cov)[0,1]
    return rs    


def main():
    subprocess.run(f"mkdir -p {TO/GROUPSTATS_DATE/'_output'}",
                   shell=True,check=True)
    for results in tqdm(RESULTS,file=sys.stdout):
        # Set what to correlate:
        model = results['model']
        contrast = results['contrast']
        cov = results['cov']
        sl_name = results['sl_name']
        # Load data:
        betas = np.load(GROUPSTATS_DIR/model/contrast/'results-whole_brain-betas.npy')
        incl_subs = np.load(GROUPSTATS_DIR/model/contrast/'results-whole_brain-incl_subs.npy')
        sub_list = pd.read_csv(DATA_SL_DIR/f'{sl_name}.csv').loc[:,'pid']
        # Correlate:
        rs = get_rs(betas, incl_subs, cov, sub_list)
        # Save correlations:
        stat_img = new_img_like(EPI,rs)
        name = f'{contrast}_{cov}_{sl_name}'
        np.save(
            TO/GROUPSTATS_DATE/'_output'/f'{name}_sl.npy',sub_list)
        np.save(
            TO/GROUPSTATS_DATE/'_output'/f'{name}.npy',rs)
        stat_img.to_filename(
            TO/GROUPSTATS_DATE/'_output'/f'{name}.nii')
        plot(
            stat_img,
            TO/GROUPSTATS_DATE/f'{name}.pdf',
            cbar_title="Correlation",
            threshold=0.05,
        )
        del betas


if __name__=='__main__':
    SUBMIT_MODE = sbmit(
        o=rf'{JOBS_DIR}/groupstats/%x_%A_%a.out',
        e=rf'{JOBS_DIR}/groupstats/%x_%A_%a.err',
        J='correlate_betas_WB',
        path=__file__,
        mem_per_cpu='40G',
        t='0-4',
    )
    if not SUBMIT_MODE:
        main()
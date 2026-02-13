"""Perform representational similarity analysis (RSA)."""


import sys
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.append(str([p for p in [Path.cwd()]+list(Path.cwd().parents) if p.name=='scripts'][0]))
from paths import RESULTS_GROUPSTATS_DIR,SCRIPTS_DIR,RESULTS_MSL_DIR,JOBS_DIR,SCRIPTS_UTILS_DIR
sys.path.append(str(SCRIPTS_DIR/'taskfmri'/'4_groupstats'))
sys.path.append(str(SCRIPTS_UTILS_DIR))
from groupstats import get_rois
from submit import sbmit


GROUPSTATS_DATE = '2025_07_26'
SL_NAME = 'nb_4423'
TO = RESULTS_MSL_DIR/'rsa'/GROUPSTATS_DATE
TO.mkdir(exist_ok=True, parents=True)

ROI_SETS = ['Yeo17','Shirer_networks','Shirer_select','S_DMN_SN','subcortical']
MOD_MAP = {
    'ts_ssrt_s':'SSRT','sd_s':'sd','tauG_s':'tauG','incorrect_stop-correct_stop':'is-cs'
}


def get_subs_betas(flm,flmc):
    subs = np.load(RESULTS_GROUPSTATS_DIR/GROUPSTATS_DATE/SL_NAME/flm/flmc/'results-whole_brain-incl_subs.npy')
    betas = np.load(RESULTS_GROUPSTATS_DIR/GROUPSTATS_DATE/SL_NAME/flm/flmc/'results-whole_brain-betas.npy')
    return subs, betas


def rsa(sub_betas_1,sub_betas_2,masks):
    """Get correlation between a subject's coefficients for a first model and
    a second model for each ROI in masks."""
    assert len(masks.shape)==4
    corrs = []
    dists = []
    for mask_idx in range(masks.shape[0]):
        mask = masks[mask_idx]
        n = mask.sum()
        corrs.append(
            np.corrcoef(sub_betas_1[mask],sub_betas_2[mask])[0,1]
        )
        dists.append(
            np.linalg.norm(sub_betas_1[mask]-sub_betas_2[mask])/np.sqrt(n)
        )
    return corrs,dists


def main():
    """Perform RSA by computing the similarity between a subject's 
    association with two modulators, over the voxels in each region / network.
    """
    data = []
    pairs = combinations([('g_s-ts_ssrt_s','ts_ssrt_s'),('g_s-sd_s','sd_s'),
        ('g_s-tauG_s','tauG_s'),('all','incorrect_stop-correct_stop')],2)
    for pair in pairs:
        pair_name = '_'.join([MOD_MAP[pair[0][1]],MOD_MAP[pair[1][1]]])
        subs1,betas1 = get_subs_betas(pair[0][0],pair[0][1])
        subs2,betas2 = get_subs_betas(pair[1][0],pair[1][1])
        shared = subs1[np.isin(subs1,subs2)]
        for roi_set in ROI_SETS:
            rois = get_rois()[roi_set]
            n_rois = len(rois['names'])
            corrs = []
            dists = []
            for sub in tqdm(shared,file=sys.stdout):
                idx1 = np.flatnonzero(subs1==sub)
                idx2 = np.flatnonzero(subs2==sub)
                assert idx1.shape==idx2.shape==(1,)
                corr,dist = rsa(betas1[idx1[0]],betas2[idx2[0]],rois['masks'])
                corrs.append(corr)
                dists.append(dist)
            data.append(pd.DataFrame(corrs,index=shared,
                columns=[n_rois*[pair_name],n_rois*['corr'],n_rois*[roi_set],rois['names']]))
            data.append(pd.DataFrame(dists,index=shared,
                columns=[n_rois*[pair_name],n_rois*['euc'],n_rois*[roi_set],rois['names']]))
        del betas1
        del betas2
    data = pd.concat(data,axis=1)
    data.to_csv(TO/'rsa.csv')


if __name__=='__main__':
    SUBMIT_MODE = sbmit(
        o=rf'{JOBS_DIR}/groupstats/%x_%A_%a.out',
        e=rf'{JOBS_DIR}/groupstats/%x_%A_%a.err',
        J='rsa',
        path=__file__,
        mem_per_cpu='70G',
        t='0-4',
    )
    if not SUBMIT_MODE:
        main()

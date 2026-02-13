"""Resamples the results at varying sample sizes to assess stability. 

Outputs are used by 6_plotting/resample.ipynb. Sampling is done with 
replacement, like the traditional bootstrap."""


import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

sys.path.append(str([p for p in Path(__file__).resolve().parents if p.name=='scripts'][0]))
from paths import RESULTS_MSL_DIR,JOBS_DIR,SCRIPTS_UTILS_DIR
sys.path.append(str(SCRIPTS_UTILS_DIR))
from submit import sbmit


GROUPSTATS_DATE = '2025_07_26'
RNG = np.random.default_rng(0)
N = 10000 # Number of resamples for each sample size
TO = RESULTS_MSL_DIR/'resample'/GROUPSTATS_DATE
TO.mkdir(exist_ok=True, parents=True)


def report_bins(title,bins):
    print(f'{title}:',list(bins))


def resample(n, betas, n_samples):
    ds = []
    for i in range(n_samples):
        sampled_betas = betas[RNG.choice(betas.shape[0], n, replace=True)] 
        ds.append(sampled_betas.mean(axis=0)/sampled_betas.std(axis=0,ddof=1))
    return ds


def resample_ds():
    models = [
        dict(
            name='prob_proactivity',
            fl_model='g_s-sd_s',
            contrast='sd_s',
            rois_name='results-Shirer_select.npz',
            rois=['rAI','lAI','dACC','rRSC','lRSC']
        ),
        dict(
            name='proactive_delaying',
            fl_model='g_s-tauG_s',
            contrast='tauG_s',
            rois_name='results-Shirer_select.npz',
            rois=['rAI','lAI','dACC','rRSC','lRSC']
        ),
        dict(
            name='ssrt',
            fl_model='g_s-ts_ssrt_s',
            contrast='ts_ssrt_s',
            rois_name='results-Shirer_select.npz',
            rois=['rAI','lAI','dACC','rRSC','lRSC']
        )
    ]
    for model in models:
        dfs = []
        rois = model['rois']
        groupstats_path = Path('/oak/stanford/groups/menon/projects/branigan/2023_abcd_glm/results/taskfmri/groupstats')
        file = np.load(
            groupstats_path/GROUPSTATS_DATE/'nb_4423'/model['fl_model']/model['contrast']/model['rois_name']
        )
        betas = np.array([file['betas'][:,file['roi_names']==roi].flatten() for roi in rois])
        for rois_idx in range(betas.shape[0]):
            # Perform resampling
            total_nsubs = betas.shape[1]
            x = np.round((10 ** np.linspace(np.log10(25),np.log10(total_nsubs),num=11))/5,decimals=0)*5
            x = x.astype(int)[:-1]
            x = np.append(x,total_nsubs)
            report_bins(model['name'], x)
            df = dict()
            for n in x:
                df[n] = resample(n, betas[rois_idx], N)
            df = pd.DataFrame(df)
            df.loc[:, 'roi'] = rois[rois_idx]
            dfs.append(df)
        pd.concat(dfs, ignore_index=True).to_csv(TO/f"ds_{model['name']}.csv")


def resample_rs():
    models = [
        dict(
            name='prob_proactivity',
            fl_model='g_s-sd_s',
            contrast='sd_s',
            roi_sets=['Shirer_networks','Yeo17','Shirer_select','S_DMN_SN','subcortical',],
            roi_sets_names=['Shirer networks','Yeo-17 networks','Shirer regions','Cognitive-control regions','Subcortical regions',]
        ),
        dict(
            name='proactive_delaying',
            fl_model='g_s-tauG_s',
            contrast='tauG_s',
            roi_sets=['Shirer_networks','Yeo17','Shirer_select','S_DMN_SN','subcortical',],
            roi_sets_names=['Shirer networks','Yeo-17 networks','Shirer regions','Cognitive-control regions','Subcortical regions',]
        ),
        dict(
            name='ssrt',
            fl_model='g_s-ts_ssrt_s',
            contrast='ts_ssrt_s',
            roi_sets=['Shirer_networks','Yeo17','Shirer_select','S_DMN_SN','subcortical',],
            roi_sets_names=['Shirer networks','Yeo-17 networks','Shirer regions','Cognitive-control regions','Subcortical regions',]
        )
    ]
    for model in models:
        dfs = []
        roi_sets = model['roi_sets']
        groupstats_path = Path('/oak/stanford/groups/menon/projects/branigan/2023_abcd_glm/results/taskfmri/groupstats')
        for rois in roi_sets:
            file = np.load(
                groupstats_path/GROUPSTATS_DATE/'nb_4423'/model['fl_model']/model['contrast']/f'results-{rois}.npz'
            )
            betas = file['betas']
            total_nsubs = betas.shape[0]
            ds = file['ds']
            # Perform resampling
            x = np.round((10 ** np.linspace(np.log10(25),np.log10(total_nsubs),num=11))/5,decimals=0)*5
            x = x.astype(int)[:-1]
            x = np.append(x,total_nsubs)
            report_bins(model['name'], x)
            df = dict()
            for n in x:
                resampled_ds = resample(n, betas, N)
                df[n] = [pearsonr(d,ds).statistic for d in resampled_ds]
            df = pd.DataFrame(df)
            df.loc[:, 'rois'] = rois
            dfs.append(df)
        pd.concat(dfs, ignore_index=True).to_csv(TO/f"rs_{model['name']}.csv")


def main():
    resample_ds()
    resample_rs()


if __name__=='__main__':
    SUBMIT_MODE = sbmit(
        o=rf'{JOBS_DIR}/groupstats/%x_%A_%a.out',
        e=rf'{JOBS_DIR}/groupstats/%x_%A_%a.err',
        J='resample',
        path=__file__,
        t='0-2',
    )
    if not SUBMIT_MODE:
        main()

"""Save within-subjects behavior, then compute on it behavioral correlations
within and between subjects and intraclass correlation coefficient. 
"""


import sys
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, BootstrapMethod

sys.path.append(str([p for p in Path(__file__).resolve().parents if p.name=='scripts'][0]))
from paths import DATA_DIR


NAMES = {
    'ssrt':'SSRT', 'sd':'Probability of proactivity', 'tauG':'Proactive delaying',
}
NAMES = NAMES | {
    f'{i}_{j}': f'{NAMES[i]} & {NAMES[j]}' for i,j in combinations(NAMES,2)
}


def save(model='PRAD'):
    # Load subject list and model parameters:
    if model=='PRAD':
        sub_list = pd.read_csv(DATA_DIR/'subjectlist'/'nb_4423.csv').loc[:,'pid']
        n = 4423
        ssrt = np.load(DATA_DIR/'behavior'/'stProc.npz')
        sd = np.load(DATA_DIR/'behavior'/'sd.npz')
        tauG = np.load(DATA_DIR/'behavior'/'tauG.npz')
    elif model=='PRAD_IR':
        sub_list = pd.read_csv(DATA_DIR/'subjectlist'/'nb_4423-pradIR_3478.csv').loc[:,'pid']
        n = 3478
        ssrt = np.load(DATA_DIR/'behavior'/'pradIR_model_ssrt.npz')
        sd = np.load(DATA_DIR/'behavior'/'pradIR_model_pPRO.npz')
        tauG = np.load(DATA_DIR/'behavior'/'pradIR_model_PDR.npz')
    else:
        assert False, 'model wrongly specified'
    # Load observed data:
    stop = np.load(DATA_DIR/'behavior'/'stop.npz')
    lr = np.load(DATA_DIR/'behavior'/'LR.npz')
    rt = np.load(DATA_DIR/'behavior'/'rt.npz')
    ssd = np.load(DATA_DIR/'behavior'/'ssdM.npz')
    # Compute derivative data:
    response_go = np.array([
        (~stop[sub]) & (~np.isnan(lr[sub])) for sub in sub_list
    ])
    response_go = np.swapaxes(response_go, 1, 2)
    true_stop = np.array([
        ( (stop[sub]) & (np.isnan(lr[sub])) ) 
        | ( stop[sub] & (~np.isnan(lr[sub])) & (~(rt[sub]<ssd[sub])) ) 
        for sub in sub_list
    ])
    true_stop = np.swapaxes(true_stop, 1, 2)
    # SSRT:
    ssrt = np.array([ssrt[sub].T for sub in sub_list])
    if model=='PRAD':
        ssd = np.array([ssd[sub].T for sub in sub_list])
        ssrt = ssrt - ssd
    ssrt[~true_stop] = np.nan
    assert ssrt.shape==(n,2,180)
    ssrt = ssrt.flatten()
    # Probability of proactivity:
    sd = np.array([sd[sub].T for sub in sub_list])
    assert sd.shape==(n,2,180)
    sd = sd.flatten()
    # Proactive delaying:
    tauG = np.array([tauG[sub].T for sub in sub_list])
    assert tauG.shape==(n,2,180)
    tauG = tauG.flatten()
    tauG[sd <= 0.5] = 0
    # Put into DataFrame
    df = pd.DataFrame({'ssrt':ssrt, 'sd':sd, 'tauG':tauG}, index=np.repeat(sub_list, 360))
    df.to_csv(DATA_DIR/'behavior'/f'mods_{model}.csv')


def sanity_check():
    df = pd.read_csv(DATA_DIR/'behavior'/'mods_PRAD.csv', index_col=0)
    df = df.groupby('pid').mean()
    df2 = pd.read_csv(DATA_DIR/'behavior'/'subject_average_mods.csv',index_col=0)
    df2.columns = ['ssrt', 'sd', 'tauG', 'rt']
    df2 = df2.loc[:, df.columns]
    pd.testing.assert_frame_equal(df, df2)


def within_subjects():
    df = pd.read_csv(DATA_DIR/'behavior'/'mods_PRAD.csv', index_col=0)
    df = df.groupby('pid').corr()
    df = df.swaplevel()
    rs = []
    for i,j in combinations(df.columns, 2):
        r = df.loc[i,j]
        r.name = f'{i}_{j}'
        rs.append(r)
    rs = pd.concat(rs,axis=1)
    rs = rs.dropna()
    print('Within subjects N:', rs.shape[0])
    summary = {}
    summary['Mean'] = rs.mean()
    summary['Standard deviation'] = rs.std()
    summary['25th percentile'] = rs.quantile(0.25)
    summary['50th percentile'] = rs.quantile(0.5)
    summary['75th percentile'] = rs.quantile(0.75)
    summary = pd.DataFrame(summary)
    summary.index = summary.index.map(NAMES)
    print(summary)
    summary.to_csv(DATA_DIR/'behavior'/'mods_PRAD_wsr.csv', float_format="%.3f")


def between_subjects():
    df = pd.read_csv(DATA_DIR/'behavior'/'mods_PRAD.csv', index_col=0)
    df = df.groupby('pid').mean()
    method = BootstrapMethod(n_resamples=10000, method='BCa', random_state=0)
    summaries = []
    for i,j in combinations(df.columns, 2):
        summary = {}
        r = pearsonr(df.loc[:,i], df.loc[:,j])
        ci = r.confidence_interval(confidence_level=0.99, method=method)
        summary['Pearson r'] = r.statistic
        summary['99% CI low'] = ci.low
        summary['99% CI high'] = ci.high
        summaries.append(pd.DataFrame(summary, index=[f'{i}_{j}']))
    summaries = pd.concat(summaries)
    summaries.index = summaries.index.map(NAMES)
    print(summaries)
    summaries.to_csv(DATA_DIR/'behavior'/'mods_PRAD_bsr.csv', float_format="%.3f")


def icc(model):
    df = pd.read_csv(DATA_DIR/'behavior'/f'mods_{model}.csv', index_col=0)
    df.loc[:,'run'] = np.tile(np.repeat([0,1], 180), df.shape[0]//360)
    df = df.reset_index()
    df = df.groupby(['pid','run']).mean()
    run0 = df.xs(0, level=1)
    run1 = df.xs(1, level=1)
    assert (run0.index==run1.index).all()
    method = BootstrapMethod(n_resamples=10000, method='BCa', random_state=0)
    summaries = []
    for i in run0.columns:
        summary = {}
        r = pearsonr(run0.loc[:,i], run1.loc[:,i])
        ci = r.confidence_interval(confidence_level=0.99, method=method)
        summary['Pearson r'] = r.statistic
        summary['99% CI low'] = ci.low
        summary['99% CI high'] = ci.high
        summaries.append(pd.DataFrame(summary, index=[i]))
    summaries = pd.concat(summaries)
    summaries.index = summaries.index.map(NAMES)
    print(summaries)
    summaries.to_csv(DATA_DIR/'behavior'/f'mods_{model}_icc.csv', float_format="%.3f")


def main():
    save('PRAD')
    save('PRAD_IR')
    sanity_check()
    within_subjects()
    between_subjects()
    icc('PRAD_IR')


if __name__=='__main__':
    main()

"""Plot results of individual-level reliability analysis checking similarity
between run 1 and 2 results per subject over ROIs and per ROI over subjects."""


import sys
from pathlib import Path
from functools import partial
from shutil import copy

import numpy as np
import pandas as pd
import matplotlib as mpl
from matplotlib import pyplot as plt
import seaborn as sns

sys.path.append(str([p for p in [Path.cwd()]+list(Path.cwd().parents) if p.name=='scripts'][0]))
from paths import RESULTS_GROUPSTATS_DIR, RESULTS_PLOTTING_DIR, DATA_DIR


mpl.rcParams['pdf.fonttype'] = 42 # Does not work with italics / math text
mpl.rcParams['figure.titlesize'] = 7
mpl.rcParams['axes.titlesize'] = 7
mpl.rcParams['axes.labelsize'] = 5
mpl.rcParams['xtick.labelsize'] = 5
mpl.rcParams['ytick.labelsize'] = 5
mpl.rcParams['legend.fontsize'] = 5
mpl.rcParams['font.size'] = 5
mpl.rcParams['lines.linewidth'] = 3/4
mpl.rcParams['font.sans-serif'] = "Arial"
mpl.rcParams['font.family'] = "sans-serif"
mpl.rcParams['mathtext.fontset'] = 'custom'
mpl.rcParams['mathtext.it'] = 'Arial:italic'
mpl.rcParams['mathtext.rm'] = 'Arial'
mpl.rcParams['mathtext.cal'] = 'Arial' # Not actually used, but suppresses a warning
mpl.rcParams['grid.color'] = "#E6E6E6"

violinplot = partial(sns.violinplot, linewidth=1/4, gap=0.1, width=1, fill=True, cut=0, split=True, inner=None, density_norm='width')
boxplot = partial(sns.boxplot, linewidth=3/4, fliersize=0, width=0.25, gap=0.4, showcaps=False, legend=False)


GROUPSTATS_DATE = '2025_07_26'
GROUPSTATS_DATE_IR = '2025_08_29'
MM_TO_INCH = 0.0393701
HCP_RESULTS_SHIRER_NETWORKS = Path('/oak/stanford/groups/menon/projects/branigan/2023_abcd_glm/data/HCP_Shirer_networks_from_WC')
TO = RESULTS_PLOTTING_DIR / 'reliability_individual'
TO.mkdir(parents=True, exist_ok=True)
CON_NAMES = pd.Series(
    ['Correct stop\nvs. correct go','Incorrect stop\nvs. correct go','Incorrect stop\nvs. correct stop','Go RT','SSRT','Probability\nof proactivity','Proactive delaying',],
    index=['correct_stop-correct_go','incorrect_stop-correct_go','incorrect_stop-correct_stop','rg_rt_s','ts_pradIR_ssrt_s','pradIR_sd_s','pradIR_tauG_s'])


def plot(name, ax, title):
    df = pd.read_csv(TO/f'{name}.csv', index_col=0)
    assert (df.columns==['rois','mod','r']).all()
    assert len(df.loc[:,'rois'].unique())==1
    if 'over_rois' in name:
        if 'ABCD' in name:
            idx = ['Correct stop\nvs. correct go','Incorrect stop\nvs. correct go','Incorrect stop\nvs. correct stop', 'Go RT','SSRT','Probability\nof proactivity','Proactive delaying']
        else:
            idx = slice(None)
        print(df.groupby('mod').median(numeric_only=True).loc[idx])
        print()
    violinplot(df, x='mod', y='r', ax=ax, color='tab:blue', alpha=1/3)
    boxplot(df, x='mod', y='r', ax=ax, color='tab:blue',)
    ax.tick_params(axis='y', left=True, labelleft=True, right=True, labelright=False)
    ax.tick_params(axis='x', rotation=360-45, bottom=True)
    ax.set_title(title)
    ax.set_xlabel('')
    ax.set_ylabel('Pearson $r$ between run 1 and 2')
    # Style:
    ax.set_axisbelow(True)
    ax.grid(True, which='both', axis='y', linestyle='--', linewidth=0.5, color='lightgrey')
    ax.tick_params(width=1/4)
    for spine in ax.spines.values():
        spine.set_linewidth(1/4)


def copy_hcp(copy_from, copy_to):
    (DATA_DIR / copy_to / 'LR').mkdir(exist_ok=True, parents=True)
    (DATA_DIR / copy_to / 'RL').mkdir(exist_ok=True, parents=True)
    assert len(list(copy_from.iterdir()))==12
    for file in copy_from.iterdir():
        name = file.name.split('_')[1]
        if name != 'WM':
            name = name.capitalize()
        if file.name.split('_')[2]=='LR':
            copy(file, DATA_DIR / copy_to / 'LR' / f'{name}.txt')
        else:
            assert file.name.split('_')[2]=='RL'
            copy(file, DATA_DIR / copy_to / 'RL' / f'{name}.txt')


def compute_over_rois_subs_hcp(rois):
    assert rois in ['Shirer_regions','Shirer_networks']
    if rois=='Shirer_regions':
        n_rois = 90
    elif rois=='Shirer_networks':
        n_rois = 14
    location = f'HCP_{rois}'
    over_rois = []
    over_subs = []
    for file in (DATA_DIR / location / 'LR').iterdir():
        r1 = pd.read_table(DATA_DIR / location / 'LR' / file.name, sep=' ', header=None).to_numpy()
        r2 = pd.read_table(DATA_DIR / location / 'RL' / file.name, sep=' ', header=None).to_numpy()
        assert r1.shape==r2.shape==(524, n_rois)
        for i in range(r1.shape[0]):
            over_rois.append([rois, file.stem, np.corrcoef(r1[i,:],r2[i,:])[0,1]])
        for i in range(r1.shape[1]):
            over_subs.append([rois, file.stem, np.corrcoef(r1[:,i],r2[:,i])[0,1]])
    over_rois = pd.DataFrame(over_rois, columns=['rois', 'mod', 'r'])
    over_subs = pd.DataFrame(over_subs, columns=['rois', 'mod', 'r'])
    over_rois.to_csv(TO/'over_rois_HCP.csv')
    over_subs.to_csv(TO/'over_subs_HCP.csv')


def compute_over_rois_subs_abcd():
    over_rois = []
    over_subs = []
    for rois in ['Shirer_networks']:
        date_sl_model_con = [
            (GROUPSTATS_DATE, 'nb_4423', 'all', 'correct_stop-correct_go'),
            (GROUPSTATS_DATE, 'nb_4423', 'all','incorrect_stop-correct_go'),
            (GROUPSTATS_DATE, 'nb_4423', 'all','incorrect_stop-correct_stop'),
            (GROUPSTATS_DATE, 'nb_4423', 'g_s-rg_rt_s','rg_rt_s'),
            (GROUPSTATS_DATE_IR, 'nb_4423-pradIR_3478', 'g_s-ts_pradIR_ssrt_s', 'ts_pradIR_ssrt_s'),
            (GROUPSTATS_DATE_IR, 'nb_4423-pradIR_3478', 'g_s-pradIR_sd_s', 'pradIR_sd_s'),
            (GROUPSTATS_DATE_IR, 'nb_4423-pradIR_3478', 'g_s-pradIR_tauG_s','pradIR_tauG_s'),
            ]
        for date, sl, model, con in date_sl_model_con:
            r1 = np.load(RESULTS_GROUPSTATS_DIR/date/sl/model/con/'1'/f'results-{rois}.npz')
            r2 = np.load(RESULTS_GROUPSTATS_DIR/date/sl/model/con/'2'/f'results-{rois}.npz')
            r1 = pd.DataFrame(r1['betas'], index=r1['incl_subs'])
            r2 = pd.DataFrame(r2['betas'], index=r2['incl_subs'])
            common_subs = r1.index.intersection(r2.index)
            r1 = r1.loc[common_subs].to_numpy()
            r2 = r2.loc[common_subs].to_numpy()
            print(con, common_subs.shape[0])
            for i in range(r1.shape[0]):
                over_rois.append([rois, CON_NAMES[con], np.corrcoef(r1[i,:],r2[i,:])[0,1]])
            for i in range(r1.shape[1]):
                over_subs.append([rois, CON_NAMES[con], np.corrcoef(r1[:,i],r2[:,i])[0,1]])
    over_rois = pd.DataFrame(over_rois, columns=['rois', 'mod', 'r'])
    over_subs = pd.DataFrame(over_subs, columns=['rois', 'mod', 'r'])
    over_rois.to_csv(TO/'over_rois_ABCD.csv')
    over_subs.to_csv(TO/'over_subs_ABCD.csv')


def plot_abcd_hcp():
    # Over regions:
    fig, axs = plt.subplots(
        figsize=(180*MM_TO_INCH,4), nrows=1, ncols=2, 
        gridspec_kw=dict(left=0.06, right=0.975, wspace=0.1, bottom=0.15), sharey=True)
    plot('over_rois_ABCD', axs[0], 'ABCD')
    plot('over_rois_HCP', axs[1], 'Human Connectome Project')
    fig.suptitle('Reliability per subject')
    fig.savefig(TO/'over_rois.png', dpi=1e3)
    # Over subjects:
    fig, axs = plt.subplots(
        figsize=(180*MM_TO_INCH,4), nrows=1, ncols=2, 
        gridspec_kw=dict(left=0.06, right=0.975, wspace=0.1, bottom=0.15), sharey=True)
    plot('over_subs_ABCD', axs[0], 'ABCD')
    plot('over_subs_HCP', axs[1], 'Human Connectome Project')
    fig.suptitle('Reliability per region')
    fig.savefig(TO/'over_subs.png', dpi=1e3)


def main():
    copy_hcp(HCP_RESULTS_SHIRER_NETWORKS, 'HCP_Shirer_networks')
    compute_over_rois_subs_hcp('Shirer_networks')
    compute_over_rois_subs_abcd()
    plot_abcd_hcp()


if __name__=='__main__':
    main()

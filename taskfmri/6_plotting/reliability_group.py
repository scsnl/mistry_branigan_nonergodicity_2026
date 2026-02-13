"""Plot results of group-level reliability analysis checking similarity between
run 1 and 2 results."""


import sys
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib as mpl
from matplotlib import pyplot as plt
from matplotlib.ticker import MultipleLocator
import seaborn as sns

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
sys.path.append(str([p for p in [Path.cwd()]+list(Path.cwd().parents) if p.name=='scripts'][0]))
from paths import RESULTS_GROUPSTATS_DIR, RESULTS_PLOTTING_DIR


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


GROUPSTATS_DATE = '2025_07_26'
GROUPSTATS_DATE_IR = '2025_08_29'
mm_to_inch = 0.0393701
TO = RESULTS_PLOTTING_DIR / 'reliability_group'
TO.mkdir(exist_ok=True, parents=True)
CON_NAMES = pd.Series(
    ['Correct stop\nvs. correct go','Incorrect stop\nvs. correct go','Incorrect stop\nvs. correct stop','Go RT','SSRT','Probability of proactivity','Proactive delaying',],
    index=['correct_stop-correct_go','incorrect_stop-correct_go','incorrect_stop-correct_stop','rg_rt_s','ts_pradIR_ssrt_s','pradIR_sd_s','pradIR_tauG_s'])
ROIS_NAMES = {'Shirer_select': 'Shirer regions', 'Shirer_networks': 'Shirer networks'}
PALETTE = {'Shirer_networks': 'tab:blue', 'Shirer_select': 'tab:orange',}


def compute_group_level():
    dfs = []
    for rois in ['Shirer_networks','Shirer_select']:
        date_sl_model_con = [
            (GROUPSTATS_DATE, 'nb_4423', 'g_s-rg_rt_s', 'rg_rt_s'),
            (GROUPSTATS_DATE_IR, 'nb_4423-pradIR_3478', 'g_s-ts_pradIR_ssrt_s', 'ts_pradIR_ssrt_s'),
            (GROUPSTATS_DATE_IR, 'nb_4423-pradIR_3478', 'g_s-pradIR_sd_s','pradIR_sd_s'),
            (GROUPSTATS_DATE_IR, 'nb_4423-pradIR_3478', 'g_s-pradIR_tauG_s','pradIR_tauG_s'),
            ]
        for date, sl, model, con in date_sl_model_con:
            r1 = np.load(RESULTS_GROUPSTATS_DIR/date/sl/model/con/'1'/f'results-{rois}.npz')['ds']
            r2 = np.load(RESULTS_GROUPSTATS_DIR/date/sl/model/con/'2'/f'results-{rois}.npz')['ds']
            df = pd.DataFrame({'Run 1':r1, 'Run 2':r2})
            df.loc[:,'ROIs'] = rois
            df.loc[:,'Model'] = CON_NAMES[con]
            dfs.append(df)
    df = pd.concat(dfs,axis=0)
    df.to_csv(TO/'group_level.csv', index=False)


def plot_group_level():
    df = pd.read_csv(TO/'group_level.csv')
    df = df.set_index(['Model','ROIs'])
    fig,axs = plt.subplots(nrows=1, ncols=4, figsize=(180*mm_to_inch,60*mm_to_inch), 
        gridspec_kw={'hspace':0.3, 'left':0.05, 'right':0.98, 'top':0.9, 'bottom':0})
    axs = axs.flatten()
    for i,model in enumerate(df.index.get_level_values('Model').unique()):
        ax = axs[i]
        locator = MultipleLocator(base=0.1)
        ax.xaxis.set_major_locator(locator)
        ax.yaxis.set_major_locator(locator)
        ax.tick_params(width=1/4)
        for spine in ax.spines.values():
            spine.set_linewidth(1/4)
        rs = {}
        assert (df.index.get_level_values('ROIs').unique()==['Shirer_networks','Shirer_select']).all()
        for rois in ['Shirer_networks','Shirer_select']:
            sns.regplot(df.loc[(model, rois)], x='Run 1', y='Run 2', ax=ax, scatter_kws={'s':1,'zorder':100}, line_kws={'lw':3/4,'zorder':200}, label=ROIS_NAMES[rois], color=PALETTE[rois], ci=95)
            assert (df.loc[(model, rois)].columns==['Run 1','Run 2']).all()
            rs[rois] = df.loc[(model, rois)].corr().loc['Run 1','Run 2']
        ax.set_xlabel('')
        ax.set_ylabel('')
        ax.tick_params(pad=0)
        ax.set_aspect('equal')
        ax.set_box_aspect(1)
        ax.annotate(f"$r$ = {rs['Shirer_networks']:.2f}", (0.1,0.9), xycoords='axes fraction', color=PALETTE['Shirer_networks'], ha='left', va='top')
        ax.annotate(f"$r$ = {rs['Shirer_select']:.2f}", (0.9,0.1), xycoords='axes fraction', color=PALETTE['Shirer_select'], ha='right', va='bottom')
        ax.set_title(model, size=6)
        ax.grid(True, which='both', axis='both', linestyle='--', linewidth=0.5,)
    ax.legend(loc='lower left', bbox_to_anchor=(0.53, 1.2))
    axs[0].set_xlabel("Run 1 Cohen's $d$")
    axs[0].set_ylabel("Run 2 Cohen's $d$")
    fig.savefig(TO/'group_level.pdf', transparent=True)


def main():
    compute_group_level()
    plot_group_level()


if __name__=='__main__':
    main()

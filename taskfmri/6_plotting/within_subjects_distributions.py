"""Plot distributions over subjects of within-subjects associations."""


import sys
from pathlib import Path
import warnings
from functools import partial

import numpy as np
import pandas as pd
import matplotlib as mpl
from matplotlib import pyplot as plt
import seaborn as sns

sys.path.append(str([p for p in [Path.cwd()]+list(Path.cwd().parents) if p.name=='scripts'][0]))
from paths import RESULTS_GROUPSTATS_DIR, RESULTS_PLOTTING_DIR
from plotting_utils import final_roi_names, SHIRER_ORDER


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
mpl.rcParams['grid.color'] = "lightgray"


GROUPSTATS_DATE = '2025_07_26'
MM_TO_INCH = 0.0393701
FROM = RESULTS_GROUPSTATS_DIR / GROUPSTATS_DATE / 'nb_4423'
TO = RESULTS_PLOTTING_DIR / 'within_subjects_distributions' / GROUPSTATS_DATE
TO.mkdir(exist_ok=True, parents=True)
MODELS = [
    ('g_s-rg_rt_s','rg_rt_s'),
    ('g_s-ts_ssrt_s', 'ts_ssrt_s'),
    ('g_s-sd_s', 'sd_s'),
    ('g_s-tauG_s', 'tauG_s'),
]
ROIS = 'Shirer_networks'


warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
violinplot = partial(sns.violinplot, linewidth=1/4, gap=0.1, width=1, fill=True, cut=0, split=True, inner='quart', color='#6098BC')
stripplot = partial(sns.stripplot, size=1, jitter=0.4, color='#6098BC', clip_on=False)


def save_df(model, contrast):
    f = np.load(FROM / model / contrast / f'results-{ROIS}.npz')
    df = pd.DataFrame(f['betas'], columns=f['roi_names'])
    df.columns = final_roi_names(df.columns)
    df = df.loc[:, SHIRER_ORDER]
    assert (df.columns == SHIRER_ORDER).all()
    df.to_csv(TO/f'{contrast}.csv', index=False)


def add_grid(outer_grid, ymin, ymax):
    inner_grid = outer_grid[:].subgridspec(nrows=1, ncols=1, wspace=0)
    ax = inner_grid.subplots()
    ax.patch.set_visible(False)
    ax.spines[:].set_visible(False)
    ax.set_ylim(ymin, ymax)
    ax.grid(True, axis='y', linestyle='--', linewidth=0.5,)
    ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)


def add_roi_labels(outer_grid, i, roi):
    inner_grid = outer_grid[i].subgridspec(nrows=1, ncols=1, wspace=0)
    ax = inner_grid.subplots()
    ax.patch.set_visible(False)
    ax.spines[['left','top','right']].set_visible(False)
    ax.set_yticks([])
    ax.set_xlim(0,1)
    ax.set_xticks([1/2], labels=[roi])


def add_violin_strip(outer_grid, ymin, ymax, df, i, roi):
    inner_grid = outer_grid[i].subgridspec(nrows=1, ncols=2, wspace=0.1)
    axs = inner_grid.subplots()
    violinplot(df.loc[:,roi], ax=axs[0])
    stripplot(df.loc[:,roi], ax=axs[1])
    axs[1].set_rasterized(True)
    for j in range(2):
        axs[j].patch.set_visible(False)
        axs[j].set_ylim(ymin, ymax)
        axs[j].set_ylabel(r'$\%$ BOLD signal change / SD behavioral measure',labelpad=0)
        axs[j].set_xticks([])
        axs[j].spines[['bottom','top','right']].set_visible(False)
        if not (i==0 and j==0):
            axs[j].spines[['left']].set_visible(False)
            axs[j].set_yticks([])
            axs[j].set_ylabel('')


def style(fig):
    for ax in fig.get_axes():
        ax.tick_params(width=1/4)
        for spine in ax.spines.values():
            spine.set_linewidth(1/4)


def main():
    np.random.seed(0) # For reproducibility of jitter in sns.stripplot
    for model,contrast in MODELS:
        # Save relevant data:
        save_df(model, contrast)
        # Read in data:
        df = pd.read_csv(TO/f'{contrast}.csv')
        # Plot:
        ymin = df.min().min()
        ymax = df.max().max()
        fig = plt.figure(figsize=(180*MM_TO_INCH, 60*MM_TO_INCH))
        outer_grid = fig.add_gridspec(nrows=1, ncols=14, wspace=0.07, left=0.06, right=0.97)
        add_grid(outer_grid, ymin, ymax)
        for i,roi in enumerate(df.columns):
            add_roi_labels(outer_grid, i, roi)
            add_violin_strip(outer_grid, ymin, ymax, df, i, roi)
        style(fig)
        fig.savefig(TO/f'{contrast}.pdf', dpi=1e3, transparent=True)


if __name__=='__main__':
    main()

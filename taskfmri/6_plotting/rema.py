"""Plot simple group-level measures versus those from a 2-stage REMA."""


import sys
from pathlib import Path
from functools import partial
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import seaborn as sns
from pymare.estimators import DerSimonianLaird

sys.path.append(str([p for p in Path(__file__).resolve().parents if p.name=='scripts'][0]))
from paths import RESULTS_PLOTTING_DIR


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


GROUPSTATS_DATE = '2025_11_19'
SCRATCH = Path('/scratch/users/branigan/2023_abcd_glm/results/taskfmri/groupstats')
MM_TO_INCH = 0.0393701
TO = RESULTS_PLOTTING_DIR / 'rema' / GROUPSTATS_DATE
TO.mkdir(exist_ok=True, parents=True)
MODELS_CONTRASTS = [
    ('g_s-rg_rt_s','rg_rt_s'),
    ('g_s-ts_ssrt_s','ts_ssrt_s'),
    ('g_s-sd_s','sd_s'),
    ('g_s-tauG_s','tauG_s'),
]
assert len(np.unique([i[1] for i in MODELS_CONTRASTS])) == len(MODELS_CONTRASTS) == 4
CON_TO_NAME = {'rg_rt_s':'Go RT', 'ts_ssrt_s':'SSRT', 'sd_s':'Probability of proactivity', 'tauG_s':'Proactive delaying'}


def fit_2srema(y, v):
    """
    y, v: arrays of shape (n_studies, n_voxels)

    Returns
    -------
    gamma_hat : (n_voxels,)
        DerSimonian-Laird random-effects estimate of the group mean gamma per voxel.
    tau2_hat  : (n_voxels,)
        DerSimonian-Laird random-effects estimate of tau squared (between-study/person variance) per voxel.
    """
    assert y.shape == v.shape
    assert y.ndim == 2
    n_studies, _ = y.shape
    X = np.ones((n_studies, 1))
    est = DerSimonianLaird()
    est.fit(y=y, v=v, X=X)
    res = est.summary()
    gamma_hat = res.fe_params[0]
    tau2_hat  = res.tau2
    return gamma_hat, tau2_hat


def compute():
    for model, contrast in MODELS_CONTRASTS:
        copy_to = SCRATCH / GROUPSTATS_DATE / 'nb_4423' / model / contrast
        y = np.load(copy_to/'y_mat.npy')
        v = np.load(copy_to/'v_mat.npy')
        gamma, tau2 = fit_2srema(y, v)
        betas_mean = np.mean(y, axis=0)
        betas_d = np.mean(y, axis=0) / np.std(y, axis=0, ddof=1)
        rema_d = gamma/np.sqrt(tau2 + np.mean(v, axis=0))
        df = pd.DataFrame(dict(gamma=gamma, tau2=tau2, rema_d=rema_d, betas_mean=betas_mean, betas_d=betas_d))
        df.to_csv(TO/f'{contrast}.csv')


def plot():

    def style(ax):
        ax.spines[['top','right']].set_visible(False)
        ax.grid(True, which='both', axis='both', linestyle='--', linewidth=0.5)
        ax.tick_params(width=1/4)
        ax.set_axisbelow(True)
        ax.set_aspect('equal')
        ax.set_box_aspect(1)
        ax.set_rasterized(True)
        for spine in ax.spines.values():
            spine.set_linewidth(1/4)

    regplot = partial(sns.regplot, scatter_kws={'s':1/2, 'alpha':1/3, 'edgecolors':'none', 'color':'#6098BC'}, line_kws={'lw':3/4, 'color':'black'})
    fig,axs = plt.subplots(nrows=2, ncols=4, figsize=(180*MM_TO_INCH,4), gridspec_kw=dict(left=0.06, right=0.98, wspace=0.175, hspace=0.3, bottom=0.07, top=0.95))
    for i, (_,contrast) in enumerate(MODELS_CONTRASTS):
        df = pd.read_csv(TO/f'{contrast}.csv', index_col=0)
        # Row 1:
        ax = axs[0,i]
        locator = MultipleLocator(base=2.5)
        ax.xaxis.set_major_locator(locator)
        ax.yaxis.set_major_locator(locator)
        ax.set_title(CON_TO_NAME[contrast], pad=5)
        regplot(df, x='betas_mean', y='gamma', ax=ax)
        r = np.corrcoef(df.loc[:, 'betas_mean'], df.loc[:, 'gamma'])[0,1]
        ax.annotate(f"$r$ = {r:.3f}", (0.1,0.9), xycoords='axes fraction')
        if i==0:
            ax.set_xlabel(r'Simple average')
            ax.set_ylabel(r'2-stage random effects meta-analysis average')
        else:
            ax.set_xlabel('')
            ax.set_ylabel('')
        style(ax)
        # Row 2:
        ax = axs[1,i]
        if contrast=='rg_rt_s':
            locator = MultipleLocator(base=0.2)
        else:
            locator = MultipleLocator(base=0.1)
        ax.xaxis.set_major_locator(locator)
        ax.yaxis.set_major_locator(locator)
        ax.set_title(CON_TO_NAME[contrast], pad=5)
        regplot(df, x='betas_d', y='rema_d', ax=ax)
        r = np.corrcoef(df.loc[:, 'betas_d'], df.loc[:, 'rema_d'])[0,1]
        ax.annotate(f"$r$ = {r:.3f}", (0.1,0.9), xycoords='axes fraction')
        if i==0:
            ax.set_xlabel(r"Simple Cohen's $d$")
            ax.set_ylabel(r"2-stage random effects meta-analysis Cohen's $d$")
        else:
            ax.set_xlabel('')
            ax.set_ylabel('')
        style(ax)
    fig.savefig(TO/'rema.pdf', dpi=1e3)


def main():
    compute()
    plot()


if __name__=='__main__':
    main()

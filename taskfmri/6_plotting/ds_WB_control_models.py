"""Plots whole brain surface renderings of Cohen's d's of groupstats results.
"""


import sys
from os.path import exists
import subprocess

import matplotlib as mpl
from tqdm import tqdm

sys.path.append(sys.argv[0][:sys.argv[0].find('scripts')+7])
from paths import (
    RESULTS_GROUPSTATS_DIR,RESULTS_PLOTTING_DIR,SCRIPTS_UTILS_DIR,JOBS_DIR)
sys.path.append(str(SCRIPTS_UTILS_DIR))
from submit import sbmit
from ds_WB import plot


mpl.rcParams['pdf.fonttype'] = 42
mpl.rcParams['font.size'] = 5
mpl.rcParams['axes.linewidth'] = 0.5
mpl.rcParams['ytick.major.width'] = 0.5
mpl.rcParams['ytick.major.size'] = 2
mpl.rcParams['xtick.major.width'] = 0.5
mpl.rcParams['xtick.major.size'] = 2
mpl.rcParams['font.sans-serif'] = "Arial"
mpl.rcParams['font.family'] = "sans-serif"
mpl.rcParams['mathtext.fontset'] = 'custom'
mpl.rcParams['mathtext.it'] = 'Arial:italic'
mpl.rcParams['mathtext.rm'] = 'Arial'
mpl.rcParams['mathtext.cal'] = 'Arial' # Not actually used, but suppresses a warning


MM_TO_INCH = 0.0393701


# Check groupstats!
GROUPSTATS_DATE = '2025_08_29'
# Control what is plotted.
GROUPSTATS_DIR = RESULTS_GROUPSTATS_DIR/GROUPSTATS_DATE
MODELS = [
    dict(model='g_s-ts_pradG_ssrt_s',con='ts_pradG_ssrt_s'),
    dict(model='g_s-pradG_sd_s',con='pradG_sd_s'),
    dict(model='g_s-pradG_tauG_s',con='pradG_tauG_s'),
    dict(model='g_s-ts_pradIR_ssrt_s',con='ts_pradIR_ssrt_s'),
    dict(model='g_s-pradIR_sd_s',con='pradIR_sd_s'),
    dict(model='g_s-pradIR_tauG_s',con='pradIR_tauG_s'),
    dict(model='g_s-ts_rvm_ssrt_s',con='ts_rvm_ssrt_s'),
    ]
OUTPUT_TO = RESULTS_PLOTTING_DIR/'ds_WB'/GROUPSTATS_DATE


def main():
    if not exists(OUTPUT_TO):
        subprocess.run(f'mkdir -p {OUTPUT_TO}',shell=True,check=False)
    for model in tqdm(MODELS,file=sys.stdout):
        if 'pradG' in model['con']:
            sl = 'nb_4423-pradG_3913'
        elif 'pradIR' in model['con']:
            sl = 'nb_4423-pradIR_3478'
        elif 'rvm' in model['con']:
            sl = 'nb_4423-rvm_3998'
        else:
            assert False
        d = GROUPSTATS_DIR / sl / model['model'] / model['con'] / 'ds.nii'
        model = d.parent.parent.name
        contrast = d.parent.name
        if d.parent.parent.name in ['all','g_s']:
            threshold=0.2
        else:
            threshold=0.1
        plot(
            d,
            f"{OUTPUT_TO}/{model}_{contrast}.pdf",
            "Cohen's $d$",
            threshold=threshold,
        )


if __name__=='__main__':
    SUBMIT_MODE = sbmit(
        o=rf'{JOBS_DIR}/groupstats/%x_%A_%a.out',
        e=rf'{JOBS_DIR}/groupstats/%x_%A_%a.err',
        J='plot_ds_WB',
        path=__file__,
        mem_per_cpu='8G',
        t='0-1', # expected to take 2 min / contrast
    )
    if not SUBMIT_MODE:
        main()

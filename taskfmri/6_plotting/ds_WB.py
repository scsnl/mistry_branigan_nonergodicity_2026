"""Plots whole brain surface renderings of Cohen's d's of groupstats results.
"""


import sys
from pathlib import Path
import warnings
from os.path import exists
import subprocess

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.gridspec import GridSpec
import matplotlib as mpl
import nilearn
from nilearn import image
from nilearn import datasets
from nilearn import plotting
from tqdm import tqdm
from cmap import Colormap

from nilearn.plotting.surf_plotting import _get_cmap_matplotlib,_get_ticks_matplotlib
from matplotlib.cm import ScalarMappable

sys.path.append(str([p for p in Path(__file__).resolve().parents if p.name=='scripts'][0]))
from paths import (
    RESULTS_GROUPSTATS_DIR,RESULTS_PLOTTING_DIR,SCRIPTS_UTILS_DIR,JOBS_DIR)
sys.path.append(str(SCRIPTS_UTILS_DIR))
from submit import sbmit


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
GROUPSTATS_DATE = '2025_07_26'
# Control what is plotted.
GROUPSTATS_DIR = RESULTS_GROUPSTATS_DIR/GROUPSTATS_DATE/'nb_4423'
MODELS = [
    dict(model='g_s-ts_ssrt_s',con='ts_ssrt_s'),
    dict(model='g_s-sd_s',con='sd_s'),
    dict(model='g_s-tauG_s',con='tauG_s'),
    dict(model='g_s-rg_rt_s',con='rg_rt_s'),
    ]
OUTPUT_TO = RESULTS_PLOTTING_DIR/'ds_WB'/GROUPSTATS_DATE


def get_colorbar_params(vmax, threshold, cmap):
    vmin = -vmax
    ticks = _get_ticks_matplotlib(vmin, vmax, threshold)
    our_cmap, norm = _get_cmap_matplotlib(cmap, vmin, vmax, threshold)
    proxy_mappable = ScalarMappable(cmap=our_cmap, norm=norm)
    return proxy_mappable, ticks


def plot(stat_img, to, cbar_title, 
         inflated=False, threshold=0.1, darkness=0.7, high_res=True, cmap='crameri:vik'):
    """Plot .nii files on the brain surface. """
    cmap = Colormap(cmap).to_mpl()
    img_data = image.get_data(stat_img)
    vmax=max(abs(np.nanmin(img_data)),abs(np.nanmax(img_data)))
    if high_res:
        fsaverage = datasets.fetch_surf_fsaverage('fsaverage')
    else:
        fsaverage = datasets.fetch_surf_fsaverage()
    if inflated:
        surf_meshes = [fsaverage.infl_left,fsaverage.infl_right]
    else:
        surf_meshes = [fsaverage.pial_left,fsaverage.pial_right]
    surfaces = [fsaverage.pial_left,fsaverage.pial_right]
    bg_maps = [fsaverage.sulc_left, fsaverage.sulc_right]
    fig = plt.figure(figsize=(60*MM_TO_INCH,60*MM_TO_INCH))
    gs = GridSpec(nrows=2,ncols=2,wspace=-0.1,hspace=-0.3,left=0,right=1,bottom=0.1,top=1)
    for row_idx,row_name in enumerate(['lateral','medial']):
        for col_idx,col_name in enumerate(['left','right']):
            ax = fig.add_subplot(gs[row_idx,col_idx],projection='3d')
            ax.set_rasterization_zorder(5)
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message="Mean of empty slice")
                fig = plotting.plot_surf_stat_map(
                    surf_meshes[col_idx],
                    nilearn.surface.vol_to_surf(stat_img, surfaces[col_idx]),
                    hemi=col_name,
                    colorbar=False,
                    view=row_name,
                    threshold=threshold,
                    bg_map=bg_maps[col_idx],
                    cmap=cmap,
                    darkness=darkness,
                    axes=ax,
                    vmax=vmax # Important to ensure left and right hemispheres use same colormap.
                )
    # Add colorbar.
    left, bottom, width, height = (0.3, 0.1, 0.4, 0.025)
    cax = fig.add_axes((left, bottom, width, height))
    proxy_mappable, ticks = get_colorbar_params(vmax, threshold, cmap)
    fig.colorbar(
        proxy_mappable, cax=cax, ticks=ticks,
        format='%.2g', orientation='horizontal')
    cax.annotate(cbar_title,(0.5,1.4),xycoords='axes fraction',ha='center')
    plt.savefig(to, dpi=1e3, transparent=True)
    plt.close('all')


def main():
    if not exists(OUTPUT_TO):
        subprocess.run(f'mkdir -p {OUTPUT_TO}',shell=True,check=False)
    for model in tqdm(MODELS,file=sys.stdout):
        d = GROUPSTATS_DIR / model['model'] / model['con'] / 'ds.nii'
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

"""Save important data from SST_pm_behav.mat, SST_pm_cog.mat, and 
SST_pm_cog_control.mat to .npz files for easy access later.
"""


import sys
from pathlib import Path
import numpy as np
from scipy.io import loadmat
sys.path.append(str([p for p in Path(__file__).resolve().parents if p.name=='scripts'][0]))
from paths import DATA_DIR


def reshape_model_ssrt(model_ssrt, experiment_stop):
    """Return the SSRT on each trial, letting SSRT be 0 on go trials."""
    assert model_ssrt.shape==(60,)
    assert experiment_stop.shape==(180,2)
    assert experiment_stop[experiment_stop==1].shape==(60,)
    assert (np.unique(experiment_stop)==[0,1]).all()
    reshaped_model_ssrt = experiment_stop.astype(float)
    reshaped_model_ssrt = reshaped_model_ssrt.T # This is crucial for the following masking reassignment, since that will use C-style indexing
    reshaped_model_ssrt[reshaped_model_ssrt==1] = model_ssrt
    reshaped_model_ssrt = reshaped_model_ssrt.T
    return reshaped_model_ssrt


def main():
    # -- Load observed behavioral data (used to get SSD) --
    mat = loadmat(DATA_DIR/'behavior'/'SST_pm_behav.mat')['extract']
    # Note that inclusions_1 checks that the stop indicator is consistent with 
    # the ABCD-provided events.tsv files.
    behav = {
        str(np.char.replace(mat[i,0][0,0][0], '_', '')):
            {'stop': mat[i][1].astype('bool'),
            'LR': mat[i][2],
            'stimLR': mat[i][3],
            'ssdM': mat[i][4],
            'rt': mat[i][5],}
        for i in range(mat.shape[0])}

    # -- Load cognitive model parameters --
    mat = loadmat(DATA_DIR/'behavior'/'SST_pm_cog.mat')['data'][0,0][0][0]
    cog = {
        str(np.char.replace(mat[i][-1][0], '_', '')): 
            {'sd': mat[i][0],
            'betaS': mat[i][1],
            'stProc': mat[i][2],
            'delta': mat[i][3],
            'tauG': mat[i][4]} 
        for i in range(mat.shape[0])}

    # -- Load cognitive model parameters for control models --
    mat = loadmat(DATA_DIR/'behavior'/'SST_pm_cog_control.mat', squeeze_me=True, simplify_cells=True)

    # -- Save --
    to = DATA_DIR/'behavior'
    # Save control cognitive model parameters:
    for model in ['rvm','pradG','pradIR']:
        np.savez(f'{to}/{model}_model_ssrt.npz', **{sub: reshape_model_ssrt(mat[model]['model_ssrt'][i], mat[model]['experiment_stop'][i]) for i,sub in enumerate(mat[model]['subjid'])})
        if model in ['pradG','pradIR']:
            for param in ['model_pPRO','model_PDR']:
                np.savez(f'{to}/{model}_{param}.npz', **{sub: mat[model][param][i] for i,sub in enumerate(mat[model]['subjid'])})
    # Save observed behavioral data:
    for param in ['ssdM','stop','rt','LR','stimLR']:
        np.savez(f'{to}/{param}.npz', **{sub : behav[sub][param] for sub in behav})
    # Save cognitive model parameters:
    for param in ['sd','betaS','stProc','delta','tauG']:
        np.savez(f'{to}/{param}.npz',**{sub : cog[sub][param] for sub in cog})


if __name__=='__main__':
    main()

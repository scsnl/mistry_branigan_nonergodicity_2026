"""Tests for get_SST_pm_cog_control_models.py.
"""


import sys
from pathlib import Path
import numpy as np
from scipy.io import loadmat
sys.path.append(str([p for p in Path(__file__).resolve().parents if p.name=='scripts'][0]))


from paths import DATA_DIR
from get_SST_pm_cog_control_models import add_pradIR


def test_add_pradIR():
    mat = loadmat(DATA_DIR/'behavior'/'SST_pm_cog_control.mat', squeeze_me=True, simplify_cells=True)
    add_pradIR(mat)
    rng = np.random.default_rng(0)
    for sub_idx in rng.choice(mat['pradIR']['subjid'].shape[0], size=100, replace=False):
        for param in ['model_ssrt','model_pPRO','model_PDR','experiment_stop']:
            prad1 = mat['prad1'][param][mat['prad1']['subjid']==mat['pradIR']['subjid'][sub_idx]]
            prad2 = mat['prad2'][param][mat['prad2']['subjid']==mat['pradIR']['subjid'][sub_idx]]
            if param=='model_ssrt':
                n_values = mat['pradIR'][param].shape[1]
                assert np.allclose(mat['pradIR'][param][sub_idx,:n_values//2], prad1, equal_nan=True)
                assert np.allclose(mat['pradIR'][param][sub_idx,n_values//2:], prad2, equal_nan=True)
            else:
                assert np.allclose(mat['pradIR'][param][sub_idx,:,0], prad1, equal_nan=True)
                assert np.allclose(mat['pradIR'][param][sub_idx,:,1], prad2, equal_nan=True)


if __name__=='__main__':
    test_add_pradIR()

"""Copy file containing PRAD parameters from control models.

To this file, add the 'pradIR' model combining 'prad1' and 'prad2' and 
experiment_stop for the 'rvm' model.
"""


import sys
from shutil import copy2
from pathlib import Path
import numpy as np
from scipy.io import loadmat,savemat
sys.path.append(str([p for p in Path(__file__).resolve().parents if p.name=='scripts'][0]))
from paths import DATA_DIR


def add_pradIR(mat):
    """Combine prad1 and prad2 into pradIR (prad independent runs)."""
    mat['pradIR'] = {}
    # Add subject ID:
    mat['pradIR']['subjid'] = mat['prad1']['subjid'][np.isin(mat['prad1']['subjid'], mat['prad2']['subjid'])]
    run1_in_IR = np.isin(mat['prad1']['subjid'], mat['pradIR']['subjid'])
    run2_in_IR = np.isin(mat['prad2']['subjid'], mat['pradIR']['subjid'])
    # Asserts ensure that after filtering on subjects in IR subject list, the subject list aligns with the IR subject list:
    assert (mat['prad1']['subjid'][run1_in_IR] == mat['pradIR']['subjid']).all()
    assert (mat['prad2']['subjid'][run2_in_IR] == mat['pradIR']['subjid']).all()
    # Add params:
    for param in ['model_ssrt','model_pPRO','model_PDR','experiment_stop']:
        assert len(mat['prad1'][param].shape)==2
        assert len(mat['prad2'][param].shape)==2
        if param=='model_ssrt':
            mat['pradIR'][param] = np.concatenate(
                (mat['prad1'][param][run1_in_IR],
                 mat['prad2'][param][run2_in_IR]),
                axis=1)
        else:
            mat['pradIR'][param] = np.concatenate(
                (mat['prad1'][param][run1_in_IR][:,:,None],
                 mat['prad2'][param][run2_in_IR][:,:,None]),
                axis=2)


def add_experiment_stop(mat):
    assert (mat['prad']['subjid']==mat['rvm']['subjid']).all()
    mat['rvm']['experiment_stop'] = mat['prad']['experiment_stop']


def main():
    copy2('/oak/stanford/groups/menon/projects/percym/2020_ABCD_SST/results/cogmodel/PRAD_multuplemodel_dynamics.mat', DATA_DIR/'behavior'/'SST_pm_cog_control.mat')
    mat = loadmat(DATA_DIR/'behavior'/'SST_pm_cog_control.mat', squeeze_me=True, simplify_cells=True)
    add_pradIR(mat)
    add_experiment_stop(mat)
    savemat(DATA_DIR/'behavior'/'SST_pm_cog_control.mat', mat)


if __name__=='__main__':
    main()

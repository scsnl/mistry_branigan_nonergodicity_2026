"""Build inclusion criteria for control models.

There is 1 inclusion criterion: SSRT >= 0 for all trials.
"""


import sys
from pathlib import Path
import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.append(str([p for p in Path(__file__).resolve().parents if p.name=='scripts'][0]))
from paths import DATA_DIR


def main():
    stop = np.load(DATA_DIR/'behavior'/'stop.npz')
    for model in ['pradG','pradIR','rvm']:
        inclusions = pd.DataFrame(columns=['good_PM_data'])
        inclusions.index.name = 'src_subject_id'
        ssrt = np.load(DATA_DIR/'behavior'/f'{model}_model_ssrt.npz')
        for sub in tqdm(ssrt.files):
            assert ssrt[sub].shape==(180,2)
            assert stop[sub].shape==(180,2)
            assert (np.unique(stop[sub])==[0,1]).all()
            if (ssrt[sub][stop[sub]==1] >= 0).all():
                inclusions.loc[sub,'good_PM_data'] = True
            else:
                inclusions.loc[sub,'good_PM_data'] = False
        inclusions.to_csv(DATA_DIR/'inclusions'/'SST'/f'inclusions_{model}.csv')


if __name__=='__main__':
    main()

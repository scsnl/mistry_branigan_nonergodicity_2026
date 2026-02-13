"""Unit tests for compare_correlations_ds.ipynb"""


import numpy as np
import pandas as pd
from plotting_utils import MAPPING,SHIRER_ORDER


def main():
    f = np.load('/oak/stanford/groups/menon/projects/branigan/2023_abcd_glm/results/taskfmri/groupstats/2025_07_26/nb_4423/g_s-rg_rt_s/rg_rt_s/results-Shirer_networks.npz')
    df = pd.DataFrame(f['ds'], index=[MAPPING[i] if i in MAPPING else i for i in f['roi_names']])
    print(df.loc[SHIRER_ORDER])

    df = pd.read_csv('/oak/stanford/groups/menon/projects/branigan/2023_abcd_glm/results/taskfmri/more_second_level/permutations/2025_07_26/between_subjects.csv')
    df = df.query('model=="all" & contrast=="correct_stop-correct_go" & cov=="rg_rt" & rois=="Shirer_networks"').copy()
    df.loc[:,'roi_name_new'] = df.loc[:,'roi_name'].replace(MAPPING)
    df = df.set_index('roi_name_new')
    print(df.loc[SHIRER_ORDER])


if __name__=='__main__':
    main()

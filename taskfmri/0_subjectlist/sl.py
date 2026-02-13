"""Write subject lists. 

The heavy lifting is done by the scripts that determine if subjects meet 
inclusion criteria (inclusions_1.py and 
inclusions_1_scanner_info_included_family_member.py)."""


import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import loadmat

sys.path.append(str([p for p in Path(__file__).resolve().parents if p.name=='scripts'][0]))
from paths import DATA_DIR


# Where to write subject lists:
SL_WHERE = DATA_DIR/'subjectlist'


def write_get_main_sub_list():
    """Write and return the main subject list nb, as well as the number of 
    subjects in it."""
    incl_where = DATA_DIR/'inclusions'/'SST' # Where to read inclusion criteria from
    incl = pd.read_csv(
        f'{incl_where}/inclusions_1_complete.csv',
        index_col='src_subject_id')
    pid = incl.index[incl.fillna(False).all(axis=1)].to_numpy()
    sub_list = pd.DataFrame(data=pid, columns=['pid'])
    sub_list['visit'] = 1
    sub_list['session'] = 1
    sub_list.to_csv(f'{SL_WHERE}/nb_{sub_list.shape[0]}.csv', index=False)
    nb_n = sub_list.shape[0]
    return sub_list['pid'],nb_n


def write_nb_proactive(main_sub_list,nb_n):
    """Write nb_proactive subject list (subjects with > 0 proactive trials for
    each run)."""
    sd_all = np.load(DATA_DIR/'behavior'/'sd.npz')
    pid = []
    for sub in main_sub_list:
        if (sd_all[sub][:,0]>0.5).any() and (sd_all[sub][:,1]>0.5).any():
            pid.append(sub)
    sub_list = pd.DataFrame(data=pid, columns=['pid'])
    sub_list['visit'] = 1
    sub_list['session'] = 1
    sub_list.to_csv(f'{SL_WHERE}/nb_{nb_n}-proactive_{sub_list.shape[0]}.csv', index=False)


def write_nb_go_proactive(main_sub_list,nb_n):
    """Write nb_go_proactive subject list (subjects with > 0 proactive go 
    trials for each run)."""
    sd_all = np.load(DATA_DIR/'behavior'/'sd.npz')
    stop_all = np.load(DATA_DIR/'behavior'/'stop.npz')
    pid = []
    for sub in main_sub_list:
        run1 = ((sd_all[sub][:,0]>0.5) & (~stop_all[sub][:,0])).any()
        run2 = ((sd_all[sub][:,1]>0.5) & (~stop_all[sub][:,1])).any()
        if run1 and run2:
            pid.append(sub)
    sub_list = pd.DataFrame(data=pid, columns=['pid'])
    sub_list['visit'] = 1
    sub_list['session'] = 1
    sub_list.to_csv(f'{SL_WHERE}/nb_{nb_n}-go_proactive_{sub_list.shape[0]}.csv', index=False)


def write_subgroups(main_sub_list,nb_n):
    """Write gamma1 and theta1 subgroup subject lists."""
    subgroups_meta = [
        dict(group='grp_gamma1',value=1,name='gamma1_below_0'),
        dict(group='grp_gamma1',value=2,name='gamma1_above_0'),
        dict(group='grp_theta1',value=1,name='theta1_below_0'),
        dict(group='grp_theta1',value=2,name='theta1_above_0'),
    ]
    all_subgroups = pd.read_csv(
        '/oak/stanford/groups/menon/projects/branigan/2023_abcd_glm/data/subgroups/sst_groups_for_fmri_21July2023.csv',
        index_col='PID')
    for subgroup_meta in subgroups_meta:
        group = subgroup_meta['group']
        value = subgroup_meta['value']
        name = subgroup_meta['name']
        values = all_subgroups.loc[main_sub_list,group].to_numpy()
        sub_list = pd.DataFrame(data=main_sub_list[values==value], columns=['pid'])
        sub_list['visit'] = 1
        sub_list['session'] = 1
        sub_list.to_csv(
            f'{SL_WHERE}/nb_{nb_n}-{name}_{sub_list.shape[0]}.csv', 
            index=False)


def write_control_models(main_sub_list,nb_n):
    for model in ['rvm','pradG','pradIR']:
        inclusions = pd.read_csv(DATA_DIR/'inclusions'/'SST'/f'inclusions_{model}.csv', index_col='src_subject_id')
        include = inclusions.index[inclusions.loc[:,'good_PM_data']]
        sub_list = pd.DataFrame(main_sub_list[np.isin(main_sub_list, include)], columns=['pid'])
        sub_list.loc[:,'visit'] = 1
        sub_list.loc[:, 'session'] = 1
        sub_list.to_csv(SL_WHERE/f'nb_{nb_n}-{model}_{sub_list.shape[0]}.csv')


def main():
    main_sub_list,nb_n = write_get_main_sub_list()
    write_nb_proactive(main_sub_list,nb_n)
    write_nb_go_proactive(main_sub_list,nb_n)
    write_subgroups(main_sub_list,nb_n)
    write_control_models(main_sub_list,nb_n)


if __name__=='__main__':
    main()    

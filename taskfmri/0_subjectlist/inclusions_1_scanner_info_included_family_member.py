"""Run after inclusions_1.py to add to the inclusions DataFrame scanner_info
and included_family_member."""


import sys
import numpy as np
import pandas as pd
sys.path.append(__file__[:__file__.find('scripts')+7])
from paths import DATA_DIR


def add_scanner_info(incl):
    """Add to the inclusion DataFrame incl the variable scanner_info, which 
    indicates whether the subject has data on the serial number of the scanner 
    they were scanned in."""
    mri_info = pd.read_csv('/oak/stanford/groups/menon/rawdata/public_BIDS/ABCD/5.1-tabulated-data/core/imaging/mri_y_adm_info.csv')
    mri_info.loc[:,'src_subject_id'] = mri_info.loc[:,'src_subject_id'].str.replace('NDAR_INV','NDARINV')
    mri_info = mri_info.set_index(['src_subject_id','eventname'])
    mri_info = mri_info.xs('baseline_year_1_arm_1',level=1) # Filter on baseline.
    mri_info = mri_info.loc[mri_info.loc[:,'mri_info_deviceserialnumber'].notna()] # Remove subjects without data on their scanner serial number data.
    incl.loc[:,'scanner_info'] = np.isin(incl.index,mri_info.index)
    return incl


def add_included_family_member(incl):
    """Add to the inclusion DataFrame incl the variable included_family_member,
    which indicates whether the subject is the unique member from their family 
    chosen for inclusion (or is excluded, while one of their siblings is 
    included)."""

    rng = np.random.default_rng(0)

    sl = incl.index[(incl==True).all(axis=1)]

    # Read in ABCD relatedness data for all subjects.
    df = pd.read_csv(
        '/oak/stanford/groups/menon/rawdata/public_BIDS/ABCD/5.1-tabulated-data/core/genetics/gen_y_pihat.csv',
        index_col='src_subject_id')
    df.index = np.char.replace(df.index.to_numpy('str'),'NDAR_INV','NDARINV')

    # From the subject list, randomly pick one subject from each family 
    # to include.
    rng.shuffle(sl.to_numpy())
    siblings = ['genetic_paired_subjectid_1','genetic_paired_subjectid_2',
                'genetic_paired_subjectid_3','genetic_paired_subjectid_4']
    for sub in sl:
        # Exclude subjects without relatedness data (6/4915 subjects).
        if sub not in df.index:
            incl.loc[sub,'included_family_member']=False
            continue
        else:
            incl.loc[sub,'included_family_member']=True
        # Exclude all of this subject's siblings. Thus, in each family, the 
        # last sibling in the randomly shuffled array "sl" is the one included.
        for sibling in df.loc[sub,siblings]:
            if pd.isna(sibling):
                break
            sibling = sibling.replace('NDAR_INV','NDARINV')
            if sibling not in sl:
                continue
            else:
                incl.loc[sibling,'included_family_member']=False

    print(
        "Number of subjects who must be excluded as siblings:",
        (incl.loc[:,'included_family_member']==False).sum())

    # Test that included subjects have no siblings among the other included 
    # subjects.
    included = incl.index[incl.loc[:,'included_family_member']==True].tolist()
    for sub in included:
        for sibling in df.loc[sub,siblings]:
            if pd.isna(sibling):
                break
            sibling = sibling.replace('NDAR_INV','NDARINV')
            assert sibling not in included

    return incl


def main():
    incl = pd.read_csv(DATA_DIR/'inclusions'/'SST'/'inclusions_1.csv',
                       index_col='src_subject_id')
    incl = add_included_family_member(incl)
    incl = add_scanner_info(incl)
    incl.to_csv(DATA_DIR/'inclusions'/'SST'/'inclusions_1_complete.csv')


if __name__=='__main__':
    main()

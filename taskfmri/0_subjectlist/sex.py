"""Report sex assigned at birth of participants."""


import sys
from pathlib import Path
import pandas as pd

sys.path.append(str([p for p in Path(__file__).resolve().parents if p.name=='scripts'][0]))
from paths import DATA_SL_DIR
ABCD_TABULATED = Path('/oak/stanford/groups/menon/rawdata/public_BIDS/ABCD/5.1-tabulated-data')


def main():
    p_demo = pd.read_csv(
        ABCD_TABULATED/'core'/'abcd-general'/'abcd_p_demo.csv',
        usecols=['src_subject_id','eventname','demo_sex_v2'],
        index_col='src_subject_id'
    )
    sex = p_demo.query('eventname=="baseline_year_1_arm_1"').loc[:,['demo_sex_v2']]
    sex.index = sex.index.str.replace('NDAR_INV','NDARINV')
    sl = pd.read_csv(
        DATA_SL_DIR/'nb_4423.csv',
        usecols=['pid'],
        index_col='pid')
    sl_sex = sl.join(sex)

    print('Sex assigned at birth')
    n_male = sl_sex.query('demo_sex_v2==1').shape[0]
    n_female = sl_sex.query('demo_sex_v2==2').shape[0]
    assert (n_male+n_female)==4423
    print('Number of males:',n_male)
    print('Number of females:',n_female)


if __name__=='__main__':
    main()

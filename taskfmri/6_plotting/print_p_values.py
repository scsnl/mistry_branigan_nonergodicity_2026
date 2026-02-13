"""Print P values for results show in figures."""


import sys
from pathlib import Path
import pandas as pd
sys.path.append(str([p for p in Path(__file__).resolve().parents if p.name=='scripts'][0]))
from paths import RESULTS_DIR
from plotting_utils import final_roi_names,SHIRER_ORDER


SD = Path(RESULTS_DIR/'taskfmri'/'Source_data')


def check():
    pd.testing.assert_frame_equal(pd.read_csv(SD/'Fig3'/'between_subjects.csv'),pd.read_csv(SD/'Fig5'/'between_subjects.csv'))
    pd.testing.assert_frame_equal(pd.read_csv(SD/'Fig3'/'within_subjects.csv'),pd.read_csv(SD/'Fig5'/'within_subjects.csv'))
    pd.testing.assert_frame_equal(pd.read_csv(SD/'Fig3'/'within_subjects.csv'),pd.read_csv(SD/'Fig7'/'within_subjects.csv'))


def print_ps(df):
    l = []
    for i in SHIRER_ORDER:
        p = df.loc[i,'p']
        if p >= 0.001:
            l.append(f"{i}={p:#.2g}")
        else:
            l.append(f"{i}<0.001")
    print(', '.join(l))
    print()


def between_subjects(fig, cov, sl_name):
    df = pd.read_csv(SD/'Fig3'/'between_subjects.csv', index_col='roi_name')
    df = df.query('cov==@cov & model=="all" & contrast=="correct_stop-correct_go" & sl_name==@sl_name & rois=="Shirer_networks"').copy()
    df.index = final_roi_names(df.index)
    assert df.shape[0]==14 and df.index.isin(SHIRER_ORDER).all()
    print(f'Figure {fig} {cov}, between subjects:')
    print_ps(df)


def within_subjects(fig, model, contrast, sl_name):
    df = pd.read_csv(SD/'Fig3'/'within_subjects.csv', index_col='roi_name')
    df = df.query('model==@model & contrast==@contrast & sl_name==@sl_name & rois=="Shirer_networks"').copy()
    df.index = final_roi_names(df.index)
    assert df.shape[0]==14 and df.index.isin(SHIRER_ORDER).all()
    print(f'Figure {fig} {contrast} {sl_name}, within subjects:')
    print_ps(df)


def rsa(fig, r0, r1, sl_name):
    df = pd.read_csv(SD/'Fig6'/'rsa.csv', index_col='roi_name')
    df = df.query('r0==@r0 & r1==@r1 & sl_name==@sl_name & rois=="Shirer_networks"').copy()
    df.index = final_roi_names(df.index)
    assert df.shape[0]==14 and df.index.isin(SHIRER_ORDER).all()
    print(f'Figure {fig} {r0} {r1}, RSA:')
    print_ps(df)


def subgroup_differences(fig, model, contrast, sl1_name, sl2_name):
    df = pd.read_csv(SD/'Fig7'/'subgroup_differences.csv', index_col='roi_name')
    df = df.query('model==@model & contrast==@contrast & sl1_name==@sl1_name & sl2_name==@sl2_name & rois=="Shirer_networks"').copy()
    df.index = final_roi_names(df.index)
    assert df.shape[0]==14 and df.index.isin(SHIRER_ORDER).all()
    print(f'Figure {fig} {contrast}, subgroup differences:')
    print_ps(df)


def main():

    check()

    # Figure 3:
    between_subjects(3, 'rg_rt', 'nb_4423')
    within_subjects(3, 'g_s-rg_rt_s', 'rg_rt_s', 'nb_4423')
    
    # Figure 5
    between_subjects(5, 'SSRT', 'nb_4423')
    within_subjects(5, 'g_s-ts_ssrt_s', 'ts_ssrt_s', 'nb_4423')
    between_subjects(5, 'sd', 'nb_4423')
    within_subjects(5, 'g_s-sd_s', 'sd_s', 'nb_4423')
    between_subjects(5, 'tauG', 'nb_4423-proactive_4137')
    within_subjects(5, 'g_s-tauG_s', 'tauG_s', 'nb_4423-proactive_4137')
    
    # Figure 6
    rsa(6, 'SSRT_sd', 'SSRT_tauG', 'nb_4423-proactive_4137')
    rsa(6, 'SSRT_sd', 'sd_tauG', 'nb_4423-proactive_4137')
    rsa(6, 'SSRT_tauG', 'sd_tauG', 'nb_4423-proactive_4137')

    # Figure 7
    within_subjects(7, 'g_s-ts_ssrt_s', 'ts_ssrt_s', 'nb_4423-gamma1_below_0_2487')
    within_subjects(7, 'g_s-ts_ssrt_s', 'ts_ssrt_s', 'nb_4423-gamma1_above_0_1936')
    subgroup_differences(7, 'g_s-ts_ssrt_s', 'ts_ssrt_s', 'nb_4423-gamma1_below_0_2487', 'nb_4423-gamma1_above_0_1936')
    within_subjects(7, 'g_s-sd_s', 'sd_s', 'nb_4423-theta1_below_0_3018')
    within_subjects(7, 'g_s-sd_s', 'sd_s', 'nb_4423-theta1_above_0_1405')
    subgroup_differences(7, 'g_s-sd_s', 'sd_s', 'nb_4423-theta1_below_0_3018', 'nb_4423-theta1_above_0_1405')
    

if __name__=='__main__':
    main()

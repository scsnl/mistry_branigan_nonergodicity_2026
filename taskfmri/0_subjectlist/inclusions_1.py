"""Build inclusion criteria for SST baseline.""" 


import sys
from os import listdir
from os.path import exists
from pathlib import Path

import numpy as np
import pandas as pd
from nilearn import image

from tqdm import tqdm
from scipy.io import loadmat

sys.path.append(str([p for p in Path(__file__).resolve().parents if p.name=='scripts'][0]))
from paths import SCRIPTS_DIR,DATA_DIR
sys.path.append(str(SCRIPTS_DIR/'taskfmri'/'2_design'))
from design import get_vols_to_censor


ABCD_PATH = Path('/oak/stanford/groups/menon/rawdata/public_BIDS/ABCD')
IMG_PATH = ABCD_PATH/'4.0-imaging-SST'/'fmriresults01'/'abcd-mproc-release4'
TLBD_PATH = ABCD_PATH/'4.0-behavior-SST'
TABULATED_PATH = ABCD_PATH/'4.0-tabulated-data'
NEED_VARS = ['sst_stim','sst_leftarrow','sst_rightarrow',
             'sst_go_resp','sst_go_rt',
             'sst_fix_resp','sst_fix_rt',
             'sst_ssd_resp','sst_ssd_rt','sst_ssd_dur',
             'sst_stopsignal_resp','sst_stopsignal_rt']


def load_PM_data():
    "Load Percy's data."

    mat = loadmat(DATA_DIR/'behavior'/'SST_pm_behav.mat')['extract']
    behav = {
        str(np.char.replace(mat[i,0][0,0][0], '_', '')):
            {'stop': mat[i][1],
            'LR': mat[i][2],
            'stimLR': mat[i][3],
            'ssdM': mat[i][4],
            'RT': mat[i][5]}
        for i in range(mat.shape[0])}
    mat = loadmat(DATA_DIR/'behavior'/'SST_pm_cog.mat')['data'][0,0][0][0]
    cog = {
        str(np.char.replace(mat[i][-1][0], '_', '')): 
            {'sd': mat[i][0],
            'betaS': mat[i][1],
            'stProc': mat[i][2],
            'delta': mat[i][3],
            'tauG': mat[i][4]} 
        for i in range(mat.shape[0])}
    converged_params = pd.read_csv(
        '/oak/stanford/groups/menon/projects/percym/2020_ABCD_SST/results/'
        'sstABCD_parameters.csv')
    # In a few rare cases, SSRT is not estimated since the stop process hits a
    # bound that prevents it from ever finishing. This results in a negative 
    # value for stProc - ssd. 
    SSRT_estimated = []
    for sub in cog:
        if (
            ((cog[sub]['stProc'][behav[sub]['stop'].astype(bool)] 
            - behav[sub]['ssdM'][behav[sub]['stop'].astype(bool)]) >= 0).all()
        ):
            SSRT_estimated.append(sub)
    return behav, cog, converged_params, SSRT_estimated


def load_tabulated_data():

    # Read in modality-specific ABCD inclusion criteria. In theory, 
    # imgincl_sst_include determines whether a subject is included in the ABCD 
    # recommended data release for SST. In fact, there are currently a few 
    # subjects who are not in the release who meet this criterion. 
    imgincl = pd.read_table(
        TABULATED_PATH/'abcd_imgincl01.txt',
        skiprows=[1],
        index_col='src_subject_id',
        usecols=['src_subject_id','eventname','imgincl_sst_include','dataset_id']
    )
    imgincl = imgincl.loc[
        imgincl.loc[:,'dataset_id']==47630
    ]
    imgincl = imgincl.loc[
        imgincl.loc[:,'eventname'] == 'baseline_year_1_arm_1'
    ]
    imgincl.index = np.char.replace(imgincl.index.tolist(),'_','')
    # CRITERION: Does ABCD recommend including this subject's SST data?
    imgincl.loc[:,'SST_recommended'] = (
        imgincl.loc[:,'imgincl_sst_include'] == 1
    )

    # Read in detailed info about MRI QC.
    mriqc = pd.read_table(
        TABULATED_PATH/'mriqcrp20301.txt',
        skiprows=[1],
        index_col='src_subject_id',
        usecols=['src_subject_id','eventname',
                 'iqc_sst_total_ser','iqc_sst_good_ser']
    )
    mriqc = mriqc.loc[mriqc.loc[:,'eventname'] == 'baseline_year_1_arm_1']
    mriqc.index = np.char.replace(mriqc.index.tolist(),'_','')
    # CRITERION: Is the imaging data satisfactory?
    mriqc.loc[:,'good_img_data'] = ( 
        (mriqc.loc[:,'iqc_sst_total_ser'] == mriqc.loc[:,'iqc_sst_good_ser']) 
        & (mriqc.loc[:,'iqc_sst_total_ser'] == 2) 
    )

    # Read in MRI machine info. 
    mri01 = pd.read_table(
        TABULATED_PATH/'abcd_mri01.txt', 
        skiprows=[1], 
        index_col='src_subject_id',
        usecols=['src_subject_id','eventname',
                 'mri_info_manufacturer','mri_info_softwareversion']
    )
    mri01 = mri01.loc[mri01.loc[:,'eventname'] == 'baseline_year_1_arm_1']
    mri01.index = np.char.replace(mri01.index.tolist(),'_','')
    # CRITERION: Can we determine how many scans to censor?
    mri01.loc[:,'good_mri_info'] = (
        pd.notna(mri01.loc[:,'mri_info_manufacturer'])
        & pd.notna(mri01.loc[:,'mri_info_softwareversion'])
    )

    return imgincl, mriqc, mri01


def merge(imgincl, mriqc, mri01):
    """
    Begin building the inclusion criteria info. The subjects included here 
    are all that appear in at least one of abcd_imgincl01, mriqcrp20301, and 
    abcd_mri01.
    """
    incl = pd.merge(
        imgincl.loc[:,['SST_recommended']],
        mriqc.loc[:,['good_img_data']],
        how='outer', validate='1:1', left_index=True, right_index=True
    )
    incl = pd.merge(
        incl,
        mri01.loc[:,['good_mri_info']],
        how='outer', validate='1:1', left_index=True, right_index=True
    )
    incl.index.name = 'src_subject_id'
    return incl


def add_ABCD_iSSRT(incl):
    # CRITERION: Does ABCD have iSSRT for the subject?
    iSSRT = pd.read_csv('/oak/stanford/groups/menon/projects/percym/'
                        '2020_ABCD_SST/data/conventional_ssrt_abcd.csv')
    incl.loc[:,'ABCD_iSSRT'] = np.isin(incl.index,iSSRT.loc[:,'ID'])
    return incl


def add_good_PM_data(incl, behav, cog, converged_params, SSRT_estimated):
    # CRITERION: Does Percy have good data for this subject?
    incl.loc[:,'good_PM_data'] = (
        np.isin(incl.index, list(behav.keys()))
        & np.isin(incl.index, list(cog.keys()))
        & np.isin(incl.index, converged_params.loc[:,'ID'])
        & np.isin(incl.index, SSRT_estimated)
    )
    return incl


def get_subs_on_oak():
    """Get list of all subjects we have on oak currently (release 4.0)."""
    abcd_dir = np.array(listdir(IMG_PATH))
    subs_on_oak = abcd_dir[np.char.find(abcd_dir,'sub') != -1]
    subs_on_oak = np.char.replace(subs_on_oak,'sub-','')
    return subs_on_oak


def two_runs_oak(sub):
    """Do we have subject's data for both runs?"""

    # Stipulate files that a subject must have in order for their data to be 
    # considered complete. We will need this later. This is for inclusion 
    # criterion '2_runs_oak'.
    needed_files = []
    for run in range(1,3):
        for file_type in ['bold.json','bold.nii','events.tsv','motion.tsv']:
            needed_files.append(
                f'_ses-baselineYear1Arm1_task-sst_run-0{run}_{file_type}'
            )

    if not exists(IMG_PATH/f'sub-{sub}'/'ses-baselineYear1Arm1'/'func'):
        return False
    baseline_data = np.array(
        listdir(IMG_PATH/f'sub-{sub}'/'ses-baselineYear1Arm1'/'func')
    )
    if len(baseline_data) == 0:
        return False
    sst_data = baseline_data[np.char.find(baseline_data,'task-sst') != -1]
    if np.isin(
               np.char.add(f'sub-{sub}', needed_files),
               sst_data
               ).all():
        return True
    else:
        return False


def enough_scans(sub):
    """Check if a subject has enough scans/volumes acquired for both runs."""
    for run in range(1,3):
        path = (
            IMG_PATH/f'sub-{sub}'/'ses-baselineYear1Arm1'/'func'/
            f'sub-{sub}_ses-baselineYear1Arm1_task-sst_run-0{run}_bold.nii')
        try:
            last_scan_time = image.get_data(path).shape[3] * 0.8
        # Some subjects may not have a fourth dimension. 
        except IndexError:
            return False
        # Some subjects have damaged data.
        except OSError:
            return False
        path = (
            IMG_PATH/f'sub-{sub}'/'ses-baselineYear1Arm1'/'func'/
            f'sub-{sub}_ses-baselineYear1Arm1_task-sst_run-0{run}_events.tsv')
        last_event_time = pd.read_table(path,sep='\t').loc[:,'onset'].iloc[-1]
        # If last event happens more than 2 seconds after last frame was 
        # acquired, then subject does not have enough scans. 
        if last_scan_time + 2 < last_event_time:
            return False
    return True


def calc_fd(motion):
    """Calculate framewise-displacement using Power et al., 2012 method."""
    fd = np.zeros(len(motion.index)-1)
    for trans in ['trans_z','trans_x','trans_y']:
        fd += np.abs(np.diff(motion[trans]))
    for rot in ['rot_z','rot_x','rot_y']:
        fd += 50*(np.pi/180)*np.abs(np.diff(motion[rot]))
    return fd


def get_motion(sub):
    """"Get mean FD for each run of a subject."""
    fds = []
    censor = get_vols_to_censor(sub)
    for run in range(1,3):
        path = (
            IMG_PATH/f'sub-{sub}'/'ses-baselineYear1Arm1'/'func'/
            f'sub-{sub}_ses-baselineYear1Arm1_task-sst_run-0{run}_motion.tsv')
        motion = pd.read_table(path,index_col='t_indx')
        motion = motion.iloc[censor:]
        fds.append(calc_fd(motion).mean())
    return np.array(fds)


def enough_events(sub):
    """Check if a subject has enough trials in both of their events files."""
    for run in range(1,3):
        path = (
            IMG_PATH/f'sub-{sub}'/'ses-baselineYear1Arm1'/'func'/
            f'sub-{sub}_ses-baselineYear1Arm1_task-sst_run-0{run}_events.tsv')
        ef = pd.read_table(path)
        if ef.shape != (181,3):
            return False
    return True


def consistent_events_with_PM(sub, behav):
    """Check if Percy's behavioral data is consistent with ABCD's."""

    stop = behav[sub]['stop'].T.flatten()
    lr = behav[sub]['LR'].T.flatten()  
    stim_lr = behav[sub]['stimLR'].T.flatten()
    ssd = behav[sub]['ssdM'].T.flatten()
    rt = behav[sub]['RT'].T.flatten()

    f1 = (IMG_PATH/f'sub-{sub}'/'ses-baselineYear1Arm1'/'func'/
          f'sub-{sub}_ses-baselineYear1Arm1_task-sst_run-01_events.tsv')
    f2 = (IMG_PATH/f'sub-{sub}'/'ses-baselineYear1Arm1'/'func'/
          f'sub-{sub}_ses-baselineYear1Arm1_task-sst_run-02_events.tsv')
    e1 = pd.read_table(f1)
    e2 = pd.read_table(f2)
    trial_types = np.append(e1.loc[:,'trial_type'].iloc[1:],
                            e2.loc[:,'trial_type'].iloc[1:],
                            axis=0)
    
    if not (
        ( (trial_types=='correct_go') | (trial_types=='correctlate_go') )
        == ( (~stop) & (lr == stim_lr) )
           ).all():
        return False

    if not (
        ( (trial_types=='incorrect_go') | (trial_types=='incorrectlate_go') )
        == ( (~stop) & (~np.isnan(lr)) & (lr != stim_lr) )
           ).all():
        return False

    if not (
        ( (trial_types=='noresp_go') )
        == ( (~stop) & (np.isnan(lr)) )
           ).all():
        return False

    if not (
        ( (trial_types=='correct_stop') )
        == ( (stop) & (np.isnan(lr)) )
           ).all():
        return False

    if not (
        ( (trial_types=='incorrect_stop') )
        == ( (stop) & (~np.isnan(lr)) & (~(rt < ssd)) )
           ).all():
        return False

    if not (
        ( (trial_types=='ssd_stop') )
        == ( (stop) & (~np.isnan(lr)) & (rt < ssd) )
           ).all():
        return False

    return True 


def consistent_events_internally(sub):
    """Check if a subject's events TSV-files and CSV-files are consistent."""

    events = pd.read_csv(
        TLBD_PATH/'baseline_year_1_arm_1'/f"{sub[:4]+'_'+sub[4:]}_baseline_year_1_arm_1_sst.csv",
        index_col=False, usecols=NEED_VARS)
    events.loc[:,'go_trial'] = pd.isna(events.loc[:,'sst_ssd_dur'])
    events.loc[:,'stim'] = np.where(events.loc[:,'sst_stim']=='left_arrow',
                                    events.loc[:,'sst_leftarrow'],
                                    events.loc[:,'sst_rightarrow'])

    f1 = (IMG_PATH/f'sub-{sub}'/'ses-baselineYear1Arm1'/'func'/
          f'sub-{sub}_ses-baselineYear1Arm1_task-sst_run-01_events.tsv')
    f2 = (IMG_PATH/f'sub-{sub}'/'ses-baselineYear1Arm1'/'func'/
          f'sub-{sub}_ses-baselineYear1Arm1_task-sst_run-02_events.tsv')
    e1 = pd.read_table(f1)
    e2 = pd.read_table(f2)
    trial_types = np.append(e1['trial_type'][1:],
                            e2['trial_type'][1:],
                            axis=0)

    # Check for consistency between how I think each of the trial types is
    # defined and the TSV files.
    
    if not (
        (trial_types=='correct_go') 
        == (events.loc[:,'stim']==events.loc[:,'sst_go_resp'])
           ).all():
        return False
    
    if not (
        (trial_types=='incorrect_go') 
        == (events.loc[:,'go_trial'] 
            & pd.notna(events.loc[:,'sst_go_resp']) 
            & (events.loc[:,'stim']!=events.loc[:,'sst_go_resp']))
           ).all():
        return False
    
    if not (
        (trial_types=='noresp_go')
        == (events.loc[:,'go_trial'] 
            & pd.isna(events.loc[:,'sst_go_resp']) 
            & pd.isna(events.loc[:,'sst_fix_resp']))
           ).all():
        return False
    
    if not (
        (trial_types=='correctlate_go')
        == (events.loc[:,'go_trial'] 
            & pd.isna(events.loc[:,'sst_go_resp'])
            & (events.loc[:,'stim']==events.loc[:,'sst_fix_resp']))
           ).all():
        return False
    
    if not (
        (trial_types=='incorrectlate_go')
        == (events.loc[:,'go_trial'] 
            & pd.isna(events.loc[:,'sst_go_resp'])
            & pd.notna(events.loc[:,'sst_fix_resp'])
            & (events.loc[:,'stim']!=events.loc[:,'sst_fix_resp']))
           ).all():
        return False
    
    if not (
        (trial_types=='correct_stop')
        == (~events.loc[:,'go_trial'] 
            & pd.isna(events.loc[:,'sst_stopsignal_resp'])
            & pd.isna(events.loc[:,'sst_ssd_resp'])
            & pd.isna(events.loc[:,'sst_fix_resp']))
           ).all():
        return False
    
    if not (
        (trial_types=='incorrect_stop')
        == (~events.loc[:,'go_trial'] 
            & pd.isna(events.loc[:,'sst_ssd_resp'])
            & (pd.notna(events.loc[:,'sst_stopsignal_resp']) 
               | pd.notna(events.loc[:,'sst_fix_resp'])))
       ).all():
        return False
    
    if not (
        (trial_types=='ssd_stop')
        == (~events.loc[:,'go_trial'] 
            & pd.notna(events.loc[:,'sst_ssd_resp']))
           ).all():
        return False
    
    return True
    

def main():

    behav, cog, converged_params, SSRT_estimated = load_PM_data()
    imgincl, mriqc, mri01 = load_tabulated_data()
    incl = merge(imgincl, mriqc, mri01)
    incl = add_ABCD_iSSRT(incl)
    incl = add_good_PM_data(incl, behav, cog, converged_params, SSRT_estimated)

    filtered_subs = incl.index[incl.fillna(False).all(axis=1)]
    subs_on_oak = get_subs_on_oak()
    # CRITERION: Do we have subject's data for both runs?
    incl.loc[
        filtered_subs[np.isin(filtered_subs, subs_on_oak, invert=True)], 
        '2_runs_oak'
        ] = False

    # Search filtered subjects who are also on oak to determine if they meet 
    # remaining criteria.
    for sub in tqdm(filtered_subs[np.isin(filtered_subs, subs_on_oak)]):
        
        # CRITERION: Do we have subject's data for both runs (continued)?
        if two_runs_oak(sub):
            incl.at[sub,'2_runs_oak'] = True
        else:
            incl.at[sub,'2_runs_oak'] = False
            continue
        
        # CRITERION: Does subject have enough scans for both runs?
        if enough_scans(sub):
            incl.at[sub,'enough_scans'] = True
        else:
            incl.at[sub,'enough_scans'] = False
            continue
        
        # CRITERION: Does subject have satisfactory motion?
        if (get_motion(sub) < 0.5).all():
            incl.at[sub,'good_FD'] = True
        else:
            incl.at[sub,'good_FD'] = False
            continue

        # CRITERION: Does subject have enough trials in events files?
        if enough_events(sub):
            incl.at[sub,'enough_events'] = True
        else:
            incl.at[sub,'enough_events'] = False
            continue
        
        # CRITERION: Does subject have TSV events files that are consistent 
        # with that subject's detailed CSV behavioral files.
        if consistent_events_internally(sub):
            incl.at[sub,'consistent_events_internally'] = True
        else:
            incl.at[sub,'consistent_events_internally'] = False
            continue

        # CRITERION: Does subject have events files consistent with Percy's 
        # data?
        incl.at[sub,'consistent_events_with_PM'] = (
            consistent_events_with_PM(sub, behav)
        )
        
    # Save it!
    incl.to_csv(DATA_DIR/'inclusions'/'SST'/'inclusions_1.csv')


if __name__ == '__main__':
    main()

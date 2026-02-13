"""Makes design matrices for a subject list and first-level model names.
"""

from os import system
from os.path import exists
import traceback
import warnings
import sys
from ast import literal_eval
from pathlib import Path

import numpy as np
import pandas as pd

from nilearn import image
from nilearn.glm.first_level import make_first_level_design_matrix
from nilearn.glm.first_level import compute_regressor

from sklearn.model_selection import ParameterGrid
from tqdm import tqdm


sys.path.append(str([p for p in Path(__file__).resolve().parents if p.name=='scripts'][0]))
from paths import SCRIPTS_DIR
sys.path.append(str(SCRIPTS_DIR/'utilities'))
from parallel import get_job


TR = 0.8
ABCD_PATH = '/oak/stanford/groups/menon/rawdata/public_BIDS/ABCD/4.0-imaging-SST/fmriresults01/abcd-mproc-release4'


def design(sub_list_path, models):
    """
    Behavioral data come from Percy. Produces design matrices for each model. 
    See naming_conventions in run_design.py for details on valid model names.
    Also produces debug files for each model, which include the parametric 
    modulator values before convolution. 
    """

    subs = pd.read_csv(sub_list_path).loc[:,'pid']
    models = ParameterGrid(literal_eval(models))
    job = get_job(subs.shape[0])
    ssd, rt, cog = load_percy_data()

    for i in tqdm(job, file=sys.stdout):

        sub = subs[i]
        print(f' Making design for {sub}...')

        # Collect subject-level data going into design matrices. 
        onsets, trial_types = get_onsets_trial_types(sub)
        pmods = get_pmods(sub, trial_types.T, ssd, rt, cog, models)
        motion = get_motion(sub)
        frame_times = get_frame_times(sub)
        
        for model in models:

            # Collect model-level data going into design matrices.
            model_trial_types = get_model_trial_types(model, trial_types, 
                                                      cog['sd'][sub])
            events = get_events(onsets, model_trial_types)
            model_pmods = get_model_pmods(model, pmods)
            additional_regressors = get_additional_regressors(
                model_pmods, motion, frame_times, onsets)
            # Put the design matrix for each run together!
            while True:
                with warnings.catch_warnings():
                    suppress_warning('singular')
                    try:
                        design_matrices = [
                            make_first_level_design_matrix(
                                frame_times[run],
                                events[run],
                                add_regs=additional_regressors[run],
                                hrf_model='spm + derivative')
                            for run in range(2)
                        ]
                        break
                    except np.linalg.LinAlgError:
                        # SVD will fail in an apparently nondeterministic way for
                        # a very small number of subjects.
                        continue
            # Save debug files and design matrices.
            model_name = get_model_name(model)
            save_debug_info(
                sub, model_name, onsets, model_trial_types, model_pmods)
            save_design_matrices(sub, model_name, design_matrices)
            
    return


def warn_with_traceback(message, category, filename, lineno, 
                        file=None, line=None):
    log = file if hasattr(file,'write') else sys.stderr
    traceback.print_stack(file=log)
    log.write(
        warnings.formatwarning(message, category, filename, lineno, line)
        )
warnings.showwarning = warn_with_traceback


def suppress_warning(name):
    # The following singularity warning seems to get raised decently liberally, 
    # including for models that have no obvious problems. It's based on the 
    # condition number of the design matrix. See full_rank in 
    # nilearn/glm/_utils.py.
    if name == 'singular':
        warnings.filterwarnings(
            "ignore", 
            message="Matrix is singular at working precision, regularizing"
            )


def load_percy_data():
    """
    Load Percy's extracted SSD and RT, and his cognitive model parameters.
    """
    path = ('/oak/stanford/groups/menon/projects/branigan/2023_abcd_glm/data/'
            'behavior')
    ssd = np.load(f'{path}/ssdM.npz')
    rt = np.load(f'{path}/rt.npz')
    params = [
        'sd','betaS','stProc','delta','tauG',
        'pradG_model_PDR','pradG_model_pPRO','pradG_model_ssrt',
        'rvm_model_ssrt',
        'pradIR_model_PDR','pradIR_model_pPRO','pradIR_model_ssrt']
    cog = {param : np.load(f'{path}/{param}.npz') 
           for param in params}
    return ssd, rt, cog


def get_vols_to_censor(sub, year=0):
    """
    Different scanners and software require that different numbers of burn-in 
    scans be censored. For ABCD's recommendations, see Release Notes ABCD Data 
    Release 4.0: 17.0 Task-Based Functional Magnetic Resonance Imaging 
    (task-fMRI). Alternatively see 
    https://wiki.abcdstudy.org/release-notes/imaging/task-fmri.html#overview.

    Args:
        sub: string subject name.
        year: baseline is 0. 
    
    Returns: 
        Number of scans that ABCD says should be censored for the subject's 
        task runs. 
    """
    if year != 0:
        raise NotImplementedError
    mi = pd.read_table(
        ('/oak/stanford/groups/menon/rawdata/public/ABCD/clinical_behavioral/'
         'abcd_mri01.txt'), 
        skiprows=[1], 
        index_col='src_subject_id',
        usecols=['src_subject_id', 'eventname', 
                 'mri_info_manufacturer', 'mri_info_softwareversion'])
    mi = mi[mi.eventname == 'baseline_year_1_arm_1']
    mi.index = np.char.replace(mi.index.to_numpy('str'), '_', '')
    if mi.at[sub, 'mri_info_manufacturer'] == 'SIEMENS':
        return 8
    elif mi.at[sub, 'mri_info_manufacturer'] == 'Philips Medical Systems':
        return 8
    elif mi.at[sub, 'mri_info_manufacturer'] == 'GE MEDICAL SYSTEMS':
        if 'DV25' in mi.at[sub, 'mri_info_softwareversion']:
            return 5
        elif 'DV26' in mi.at[sub, 'mri_info_softwareversion']:
            return 16
        else:
            assert False
    else:
        assert False


def get_onsets_trial_types(sub):
    """
    Reads onsets and trial types from ABCD-provided events.tsv files.
    
    Args:
        sub: string subject name.
    
    Returns: 
        Tuple -- ((2,180) array of onsets for subtrials within 
        each of 2 SST runs, (2,180) array of trial types for 
        subtrials within each of 2 SST runs).
    """

    f1 = (f'{ABCD_PATH}/sub-{sub}/ses-baselineYear1Arm1/func/'
          f'sub-{sub}_ses-baselineYear1Arm1_task-sst_run-01_events.tsv')
    f2 = (f'{ABCD_PATH}/sub-{sub}/ses-baselineYear1Arm1/func/'
          f'sub-{sub}_ses-baselineYear1Arm1_task-sst_run-02_events.tsv')
    e1 = pd.read_table(f1)
    e2 = pd.read_table(f2)
    raw_onsets = np.append(
        np.expand_dims(e1.loc[1:,'onset'], 0),
        np.expand_dims(e2.loc[1:,'onset'], 0), 
        0)
    adjusted_onsets = raw_onsets - (get_vols_to_censor(sub) * 0.8)
    trial_types = np.append(
        np.expand_dims(e1.loc[1:,'trial_type'], 0),
        np.expand_dims(e2.loc[1:,'trial_type'], 0),
        0)
    assert adjusted_onsets.shape == (2, 180)
    assert trial_types.shape == (2, 180)
    return adjusted_onsets, trial_types


def make_modulator(condition, pmod, mean_center=True, standardize=False):
    """
    Get parametric modulator condition * pmod.

    Args:
        pmod: (180,2) parametric modulator.
        condition: (180,2) boolean indicator array.
        mean_center: whether to subtract the mean during the condition
        standardize: whether to subtract the mean and divide by the standard 
          deviation during the condition.
    
    Returns:
        modulator: (180,2) parametric modulator condition * pmod, possibly
          mean-centered or standardized over the condition.
    """
    assert pmod.shape == (180,2)
    assert condition.shape == (180,2)
    assert condition.dtype == bool
    if standardize == True: mean_center = True

    modulator = np.zeros((180,2))
    for run in range(2):
        run_cond_mod = pmod[condition[:,run], run]
        if condition[:,run].sum() <= 1:
            continue
        if run_cond_mod.max() == run_cond_mod.min():
            continue
        modulator[condition[:,run], run] = run_cond_mod 
        if mean_center:
            modulator[condition[:,run], run] -= run_cond_mod.mean()
            if standardize:
                modulator[condition[:,run], run] /= run_cond_mod.std(ddof=1)
    assert not np.isnan(modulator).any()
    assert np.allclose(modulator[~condition],0)
    pmax = pmod.max(axis=0,where=condition,initial=-np.inf)
    pmin = pmod.min(axis=0,where=condition,initial=np.inf)
    if (condition.sum(axis=0)>1).all() and (pmax != pmin).all():
        if mean_center:
            assert np.allclose(modulator.mean(axis=0,where=condition),0)
        if standardize:
            assert np.allclose(modulator.std(axis=0,where=condition,ddof=1),1)
    return modulator


def get_last_ssd(stop, ssd):
    """
    Get a subject's (180,2) array of most recent stop signal delays observed.
    """
    on_after_first_stop = np.zeros((180,2),dtype=bool)
    last_ssd = np.zeros((180,2))
    for run in range(2):
        # Get indices of trials where a subject updates their most recent 
        # stop signal delay observed. 
        ssd_update_indices = np.insert(np.nonzero(stop[:, run])[0],0,0)
        # For all 180 trials, get result of mapping trial x to the trial with
        # the most recent stop signal delay observed during x.
        last_ssd_indices = \
            np.repeat(ssd_update_indices,
                      np.diff(np.insert(ssd_update_indices,
                                        ssd_update_indices.shape[0],
                                        180))
            )
        last_ssd[:,run] = ssd[:,run][last_ssd_indices]
        on_after_first_stop[:,run] = np.arange(180)>=ssd_update_indices[1]
    return on_after_first_stop, last_ssd


def get_trials_since_stop(stop):
    """Get trials_since_stop modulator and condition over which it's valid.
    
    Returns:
        trials_since_stop: (180,2) array of number of trials since last stop,
          valid for all trials after the first stop trial; resets to 0 on the 
          first go trial after a stop
        cond: (180,2) boolean array indicating when trials_since_stop contains 
          valid modulator values
    """
    after_first_stop = np.zeros((180,2),dtype=bool)
    trials_since_stop = np.zeros((180,2))
    for run in range(2):
        go_after_stop = np.insert((stop[:-1,run] & ~stop[1:,run]),0,False)
        go_after_stop_indices = np.insert(np.nonzero(go_after_stop)[0],0,0)
        last_go_after_stop_indices = \
            np.repeat(go_after_stop_indices, 
                      np.diff(np.insert(go_after_stop_indices,
                                        go_after_stop_indices.shape[0],
                                        180))
        )
        trials_since_stop[:,run] = np.arange(180) - last_go_after_stop_indices
        after_first_stop[:,run] = np.arange(180)>=go_after_stop_indices[1]
    return after_first_stop, trials_since_stop


def get_pmods(sub, trial_types, ssd, rts, cog, models):
    """
    Apply necessary transforms (e.g, de-meaning, masking) to RT and cognitive 
    model parameters to build parametric modulators.
    """

    pmods = {}

    all_trial_types = np.ones((180,2),dtype=bool)
    go = np.isin(trial_types, 
        ['correct_go','incorrect_go','correctlate_go',
        'incorrectlate_go','noresp_go'])
    stop = np.isin(trial_types, 
        ['correct_stop','incorrect_stop','ssd_stop'])
    assert (go | stop).all()
    correct_go = np.isin(trial_types, ['correct_go'])
    response_go = np.isin(trial_types, ['correct_go','incorrect_go',
                                    'correctlate_go', 'incorrectlate_go'])
    correct_stop = np.isin(trial_types, ['correct_stop'])
    incorrect_stop = np.isin(trial_types, ['incorrect_stop'])
    true_stop = correct_stop | incorrect_stop
    proactive = (cog['sd'][sub] > 0.5)

    # rt (reaction time) modulators:
    rt = rts[sub]
    pmods['rg_rt'] = make_modulator(response_go, rt, mean_center=True)
    pmods['is_rt'] = make_modulator(incorrect_stop, rt, mean_center=True)
    pmods['rg_rt_s'] = make_modulator(response_go, rt, standardize=True)
    pmods['is_rt_s'] = make_modulator(incorrect_stop, rt, standardize=True)

    # drift (drift rate) modulators:
    drift = np.abs(cog['delta'][sub])
    pmods['drift'] = make_modulator(all_trial_types, drift, mean_center=True)
    pmods['cg_drift'] = make_modulator(correct_go, drift, mean_center=True)
    pmods['cs_drift'] = make_modulator(correct_stop, drift, mean_center=True)
    pmods['is_drift'] = make_modulator(incorrect_stop, drift, mean_center=True)
    pmods['drift_s'] = make_modulator(all_trial_types, drift, standardize=True)
    pmods['cg_drift_s'] = make_modulator(correct_go, drift, standardize=True)
    pmods['cs_drift_s'] = make_modulator(correct_stop, drift, standardize=True)
    pmods['is_drift_s'] = make_modulator(incorrect_stop, drift, standardize=True)
    pmods['cg_drift_s2'] = make_modulator(correct_go, pmods['drift_s'], mean_center=False)
    pmods['cs_drift_s2'] = make_modulator(correct_stop, pmods['drift_s'], mean_center=False)
    pmods['is_drift_s2'] = make_modulator(incorrect_stop, pmods['drift_s'], mean_center=False)

    # sd (probability of proactivity) modulators:
    sd = cog['sd'][sub]
    pmods['sd'] = make_modulator(all_trial_types, sd, mean_center=True)
    pmods['cg_sd'] = make_modulator(correct_go, sd, mean_center=True)
    pmods['cs_sd'] = make_modulator(correct_stop, sd, mean_center=True)
    pmods['is_sd'] = make_modulator(incorrect_stop, sd, mean_center=True)
    pmods['sd_s'] = make_modulator(all_trial_types, sd, standardize=True)
    pmods['g_sd_s'] = make_modulator(go, sd, standardize=True)
    pmods['s_sd_s'] = make_modulator(stop, sd, standardize=True)
    pmods['cg_sd_s'] = make_modulator(correct_go, sd, standardize=True)
    pmods['cs_sd_s'] = make_modulator(correct_stop, sd, standardize=True)
    pmods['is_sd_s'] = make_modulator(incorrect_stop, sd, standardize=True)
    pmods['cg_sd_s2'] = make_modulator(correct_go, pmods['sd_s'], mean_center=False)
    pmods['cs_sd_s2'] = make_modulator(correct_stop, pmods['sd_s'], mean_center=False)
    pmods['is_sd_s2'] = make_modulator(incorrect_stop, pmods['sd_s'], mean_center=False)
    
    # distance from 0.5 sd (proactive confidence) modulators:
    distance_sd = np.abs(cog['sd'][sub]-0.5)
    pmods['distance_sd'] = make_modulator(all_trial_types, distance_sd, mean_center=True)
    pmods['cg_distance_sd'] = make_modulator(correct_go, distance_sd, mean_center=True)
    pmods['cs_distance_sd'] = make_modulator(correct_stop, distance_sd, mean_center=True)
    pmods['is_distance_sd'] = make_modulator(incorrect_stop, distance_sd, mean_center=True)
    pmods['distance_sd_s'] = make_modulator(all_trial_types, distance_sd, standardize=True)
    pmods['cg_distance_sd_s'] = make_modulator(correct_go, distance_sd, standardize=True)
    pmods['cs_distance_sd_s'] = make_modulator(correct_stop, distance_sd, standardize=True)
    pmods['is_distance_sd_s'] = make_modulator(incorrect_stop, distance_sd, standardize=True)

    # last_ssd (most recent stop signal delay experienced) modulators:
    on_after_first_stop, last_ssd = get_last_ssd(true_stop, ssd[sub])
    pmods['last_ssd'] = make_modulator(on_after_first_stop, last_ssd, mean_center=True)
    pmods['cg_last_ssd'] = make_modulator(correct_go&on_after_first_stop, last_ssd, mean_center=True)
    pmods['cs_last_ssd'] = make_modulator(correct_stop&on_after_first_stop, last_ssd, mean_center=True)
    pmods['is_last_ssd'] = make_modulator(incorrect_stop&on_after_first_stop, last_ssd, mean_center=True)
    pmods['last_ssd_s'] = make_modulator(on_after_first_stop, last_ssd, standardize=True)
    pmods['cg_last_ssd_s'] = make_modulator(correct_go&on_after_first_stop, last_ssd, standardize=True)
    pmods['cs_last_ssd_s'] = make_modulator(correct_stop&on_after_first_stop, last_ssd, standardize=True)
    pmods['is_last_ssd_s'] = make_modulator(incorrect_stop&on_after_first_stop, last_ssd, standardize=True)

    # tauG (proactive delaying) modulators:
    tauG = proactive * cog['tauG'][sub]
    pmods['tauG'] = make_modulator(all_trial_types, tauG, mean_center=True)
    pmods['cg_tauG'] = make_modulator(correct_go, tauG, mean_center=True)
    pmods['cs_tauG'] = make_modulator(correct_stop, tauG, mean_center=True)
    pmods['is_tauG'] = make_modulator(incorrect_stop, tauG, mean_center=True)
    pmods['tauG_s'] = make_modulator(all_trial_types, tauG, standardize=True)
    pmods['g_tauG_s'] = make_modulator(go, tauG, standardize=True)
    pmods['s_tauG_s'] = make_modulator(stop, tauG, standardize=True)
    pmods['cg_tauG_s'] = make_modulator(correct_go, tauG, standardize=True)
    pmods['cs_tauG_s'] = make_modulator(correct_stop, tauG, standardize=True)
    pmods['is_tauG_s'] = make_modulator(incorrect_stop, tauG, standardize=True)
    pmods['cg_tauG_s2'] = make_modulator(correct_go, pmods['tauG_s'], mean_center=False)
    pmods['cs_tauG_s2'] = make_modulator(correct_stop, pmods['tauG_s'], mean_center=False)
    pmods['is_tauG_s2'] = make_modulator(incorrect_stop, pmods['tauG_s'], mean_center=False)
    pmods['tauG_uc'] = make_modulator(all_trial_types, tauG, mean_center=False)

    # betaS (stopping expectancy) modulators:
    betaS = cog['betaS'][sub]
    pmods['ts_betaS'] = make_modulator(true_stop, betaS, mean_center=True)
    pmods['cs_betaS'] = make_modulator(correct_stop, betaS, mean_center=True)
    pmods['is_betaS'] = make_modulator(incorrect_stop, betaS, mean_center=True)
    pmods['ts_betaS_s'] = make_modulator(true_stop, betaS, standardize=True)
    pmods['cs_betaS_s'] = make_modulator(correct_stop, betaS, standardize=True)
    pmods['is_betaS_s'] = make_modulator(incorrect_stop, betaS, standardize=True)

    # ssrt (stop signal reaction time) modulators:
    ssrt = cog['stProc'][sub] - ssd[sub]
    assert (ssrt[true_stop] >= 0).all(), f'SSRT is negative for {sub}!'
    pmods['ts_ssrt'] = make_modulator(true_stop, ssrt, mean_center=True)
    pmods['cs_ssrt'] = make_modulator(correct_stop, ssrt, mean_center=True)
    pmods['is_ssrt'] = make_modulator(incorrect_stop, ssrt, mean_center=True)
    pmods['ts_ssrt_s'] = make_modulator(true_stop, ssrt, standardize=True)
    pmods['cs_ssrt_s'] = make_modulator(correct_stop, ssrt, standardize=True)
    pmods['is_ssrt_s'] = make_modulator(incorrect_stop, ssrt, standardize=True)
    pmods['cs_ssrt_s2'] = make_modulator(correct_stop, pmods['ts_ssrt_s'], mean_center=False)
    pmods['is_ssrt_s2'] = make_modulator(incorrect_stop, pmods['ts_ssrt_s'], mean_center=False)

    # trials_since_stop modulators:
    after_first_stop, trials_since_stop = get_trials_since_stop(true_stop)
    pmods['trials_since_stop'] = make_modulator(after_first_stop, trials_since_stop, mean_center=True)
    pmods['cg_trials_since_stop'] = make_modulator(correct_go&after_first_stop, trials_since_stop, mean_center=True)
    pmods['cs_trials_since_stop'] = make_modulator(correct_stop&after_first_stop, trials_since_stop, mean_center=True)
    pmods['is_trials_since_stop'] = make_modulator(incorrect_stop&after_first_stop, trials_since_stop, mean_center=True)
    pmods['trials_since_stop_s'] = make_modulator(after_first_stop, trials_since_stop, standardize=True)
    pmods['cg_trials_since_stop_s'] = make_modulator(correct_go&after_first_stop, trials_since_stop, standardize=True)
    pmods['cs_trials_since_stop_s'] = make_modulator(correct_stop&after_first_stop, trials_since_stop, standardize=True)
    pmods['is_trials_since_stop_s'] = make_modulator(incorrect_stop&after_first_stop, trials_since_stop, standardize=True)

    # -- Control model modulators --
    #   model_ssrt = stProc - ssd
    #   model_pPRO = sd
    #   model_PDR = tauG
    all_pmod_names = [pn for model in models for pn in model['pmod_names']]
    pradG = any('pradG' in pn for pn in all_pmod_names)
    rvm = any('rvm' in pn for pn in all_pmod_names)
    pradIR = any('pradIR' in pn for pn in all_pmod_names)
    assert sum([pradG, rvm, pradIR]) <= 1

    # pradG:
    if pradG:
        pradG_proactive = (cog['pradG_model_pPRO'][sub] > 0.5)
        pradG_ssrt = cog['pradG_model_ssrt'][sub]
        assert (pradG_ssrt[true_stop] >= 0).all(), f'SSRT is negative for {sub}!'
        pradG_sd = cog['pradG_model_pPRO'][sub]
        pradG_tauG = pradG_proactive * cog['pradG_model_PDR'][sub]
        pmods['ts_pradG_ssrt_s'] = make_modulator(true_stop, pradG_ssrt, standardize=True)
        pmods['pradG_sd_s'] = make_modulator(all_trial_types, pradG_sd, standardize=True)
        pmods['pradG_tauG_s'] = make_modulator(all_trial_types, pradG_tauG, standardize=True)

    # rvm:
    if rvm:
        rvm_ssrt = cog['rvm_model_ssrt'][sub]
        assert (rvm_ssrt[true_stop] >= 0).all(), f'SSRT is negative for {sub}!'
        pmods['ts_rvm_ssrt_s'] = make_modulator(true_stop, rvm_ssrt, standardize=True)

    # pradIR:
    if pradIR:
        pradIR_proactive = (cog['pradIR_model_pPRO'][sub] > 0.5)
        pradIR_ssrt = cog['pradIR_model_ssrt'][sub]
        assert (pradIR_ssrt[true_stop] >= 0).all(), f'SSRT is negative for {sub}!'
        pradIR_sd = cog['pradIR_model_pPRO'][sub]
        pradIR_tauG = pradIR_proactive * cog['pradIR_model_PDR'][sub]
        pmods['ts_pradIR_ssrt_s'] = make_modulator(true_stop, pradIR_ssrt, standardize=True)
        pmods['pradIR_sd_s'] = make_modulator(all_trial_types, pradIR_sd, standardize=True)
        pmods['pradIR_tauG_s'] = make_modulator(all_trial_types, pradIR_tauG, standardize=True)

    return pmods


def get_motion(sub):
    where = f'/scratch/users/branigan/ABCD/{sub}/visit1/session1/fmri'
    motion = [
        pd.read_csv(
            f'{where}/sst_run-0{run+1}/process/rp_I.txt',
            names=['rot_z','rot_x','rot_y','trans_z','trans_x','trans_y'])
        for run in range(2)
        ]
    return motion


def get_frame_times(sub):
    where = '/scratch/users/branigan/ABCD'
    num_scans_0 = image.get_data(
        f'{where}/{sub}/visit1/session1/fmri/'
        'sst_run-01/process/6swI.nii').shape[3]
    num_scans_1 = image.get_data(
        f'{where}/{sub}/visit1/session1/fmri/'
        'sst_run-02/process/6swI.nii').shape[3]
    return np.arange(num_scans_0) * TR, np.arange(num_scans_1) * TR


def get_model_trial_types(model, trial_types, sd):
    """Get model trial types/intercepts."""

    if model['intercept'] == 'all':
        return trial_types
    
    elif model['intercept'] == 'p_np':
        return np.where(sd > 0.5, 'proactive', 'not_proactive').T
    
    elif model['intercept'] == 'g_s':
        return np.where(
            np.isin(trial_types, ['correct_stop','incorrect_stop','ssd_stop']), 
            'stop',
            'go'
        )
    
    elif model['intercept'] == 'g_ts_ssds':
        go = np.isin(trial_types, 
                     ['correct_go','incorrect_go','correctlate_go',
                      'incorrectlate_go','noresp_go'])
        true_stop = np.isin(trial_types,
                            ['correct_stop','incorrect_stop'])
        ssd_stop = np.isin(trial_types, ['ssd_stop'])
        model_trial_types = np.select(
            [go, true_stop, ssd_stop],
            ['go','true_stop','ssd_stop'],
            'error'
        )
        assert not (model_trial_types == 'error').any()
        return model_trial_types
    
    elif model['intercept'] == 'pe': # post error
        go = np.isin(trial_types, 
                     ['correct_go','incorrect_go','correctlate_go',
                      'incorrectlate_go','noresp_go'])
        go_after_correct_go = np.insert(
            go[:,1:] & (trial_types[:,:-1] == 'correct_go'), 
            0, 
            False,
            axis=1
        )
        go_after_correct_stop = np.insert(
            go[:,1:] & (trial_types[:,:-1] == 'correct_stop'), 
            0, 
            False,
            axis=1
        )
        go_after_incorrect_stop = np.insert(
            go[:,1:] & (trial_types[:,:-1] == 'incorrect_stop'), 
            0, 
            False,
            axis=1
        )
        other_go = (
            go 
            & ~go_after_correct_go 
            & ~go_after_correct_stop
            & ~go_after_incorrect_stop
        )
        return np.select(
            [go_after_correct_go, go_after_correct_stop, 
            go_after_incorrect_stop, other_go],
            ['go_after_correct_go', 'go_after_correct_stop', 
            'go_after_incorrect_stop','other_go'],
            trial_types
        )
    
    elif model['intercept'] == 'task':
        return np.full_like(trial_types,'task',dtype=object)

    else:
        assert False, ("'intercept' must be one of 'all', 'p_np', 'g_s'," 
                       "'g_ts_ssds', 'pe'.")


def get_events(onsets, trial_types):
    events = [
        pd.DataFrame({'onset': onsets[run],
                      'trial_type': trial_types[run], 
                      'duration': np.zeros(180)}) 
        for run in range(2)
        ]
    return events


def get_model_pmods(model, pmods):
    return {i:pmods[i] for i in model['pmod_names']}


def get_additional_regressors(pmods, motion, frame_times, onsets):
    """
    For each of two runs, get motion (unconvolved) and, if pmods is not empty, 
    one or more convolved parametric modulators. Additional is meant with 
    respect to the regressors make_first_level_design_matrix will prepare when 
    the add_regs keyword is not given (e.g., condition-specific intercepts, 
    drift terms)

    Returns:
        A list of two DataFrames containing additional regressors (motion and
        maybe one or more convolved parametric modulators) for the two runs. 
    """
    additional_regressors = []

    for run in range(2):

        convolved_pmods = pd.DataFrame(index=np.arange(len(frame_times[run])))
        for pmod_name in pmods:
            # Modulators that are all 0 are not included! Thus, the 
            # design matrices for runs 1 and 2 may differ in their 
            # pmods. (They may also differ in their intercepts since 
            # the two runs may not contain the same trial types.)
            if (pmods[pmod_name][:,run] == 0).all():
                continue
            reg, reg_names = compute_regressor(
                (onsets[run], np.zeros(180), pmods[pmod_name][:,run]),
                con_id=pmod_name, 
                hrf_model='spm + derivative', 
                frame_times=frame_times[run])
            convolved_pmods.loc[:,reg_names] = reg
        # Add motion to  HRF-convolved parametric modulators.
        assert (convolved_pmods.index == motion[run].index).all()
        additional_regressors.append(
            pd.concat([convolved_pmods, motion[run]], axis=1))
    
    return additional_regressors


def get_model_name(model):
    if model['pmod_names'] == []:
        model_name = f"{model['intercept']}"
    else:
        model_name = (f"{model['intercept']}"
                      f"-{'-'.join(model['pmod_names'])}")
    return model_name


def save_debug_info(sub, model_name, onsets, model_trial_types, model_pmods):
    for run in range(2):
        run_model_pmods = {model_pmod: model_pmods[model_pmod][:,run] 
                           for model_pmod in model_pmods}
        debug_file = pd.DataFrame({'onsets': onsets[run],
                                   'trial_types': model_trial_types[run],
                                   **run_model_pmods})
        where = f'/scratch/users/branigan/ABCD/{sub}/visit1/session1/fmri/sst_run-0{run+1}'
        if not exists(f'{where}/debug'):
            system(f'mkdir {where}/debug')
        debug_file.to_csv(f'{where}/debug/{model_name}.csv', index=False)
    return


def save_design_matrices(sub, model_name, design_matrices):
    for run in range(2):
        where = f'/scratch/users/branigan/ABCD/{sub}/visit1/session1/fmri/sst_run-0{run+1}'
        if not exists(f'{where}/design_matrices'):
            system(f'mkdir {where}/design_matrices')
        design_matrices[run].to_csv(
            f'{where}/design_matrices/{model_name}.csv', index=False)
    return


if __name__ == '__main__':
    # Default np warnings get raised, so none of these risk being missed 
    # (helpful for get_pmods).
    np.seterr(divide='raise',over='raise',under='ignore',invalid='raise')
    design(sys.argv[1], sys.argv[2])

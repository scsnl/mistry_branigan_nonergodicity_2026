"""Rerun some first-level fMRI GLMs.

A small number of subjects may require more memory than the 12GB requested
by run_individualstats. This script reruns the array members that fail at 12GB
with 64 GB.
"""


import sys
import datetime
from pathlib import Path
from sklearn.model_selection import ParameterGrid
sys.path.append(str([p for p in Path(__file__).resolve().parents if p.name=='scripts'][0]))
from paths import SCRIPTS_DIR
sys.path.append(str(SCRIPTS_DIR/'utilities'))
sys.path.append(str(SCRIPTS_DIR/'taskfmri'/'2_design'))
from submit import submit_individualstats
from run_design import first_level_models


def get_flm_fit_specs(first_level_models):
    flm_fit_specs = []
    for flm in ParameterGrid(first_level_models):
        if len(flm['pmod_names']) == 0:
            flmn = [flm['intercept']]
            flmc = []
        else:
            flmn = [f"{flm['intercept']}-{'-'.join(flm['pmod_names'])}"]
            flmc = flm['pmod_names']
        if flm['intercept'] == 'g_s':
            flmc.extend(['stop-go','stop','go'])
        elif flm['intercept'] == 'all':
            flmc.extend(['correct_stop-correct_go','incorrect_stop-correct_go',
                         'incorrect_stop-correct_stop','correct_go',
                         'correct_stop','incorrect_stop'])
        elif flm['intercept'] == 'task':
            flmc.extend(['task'])
        else:
            assert False
        flm_fit_specs.append(
            dict(first_level_model_name=flmn,first_level_model_contrast=flmc)
        )
    return flm_fit_specs


if __name__ == '__main__':

    #  --------------------
    #     SUBJECT LIST    
    # --------------------    
    sub_list_name = 'nb_4423'

    # ---------------------------------
    #     FIRST-LEVEL MODELS TO FIT    
    # ---------------------------------
    # Each dict specifies a first-level model to run and contrasts to save for 
    # it.
    first_level_models = get_flm_fit_specs(first_level_models)

    # ----------------------
    #     JOB PARAMETERS     
    # ----------------------
    array_length = None
    time_days = 1
    time_hours = 0
    cpus_per_task = 1
    mem_per_cpu = 64
    
    now = datetime.datetime.now()
    start_time = (
        f'{now.year}_{now.month}_{now.day}' if now.month > 9 
        else f'{now.year}_0{now.month}_{now.day}'
    )
    job_name = f'{start_time}_indiv'

    submit_individualstats(
        sub_list_name=sub_list_name, 
        first_level_models=first_level_models, 
        array_length=array_length, 
        time_days=time_days, 
        time_hours=time_hours, 
        mem_per_cpu=mem_per_cpu, 
        cpus_per_task=cpus_per_task, 
        job_name=job_name, 
        argv=sys.argv,
        partition='normal,owners',
        custom_array='160,299' # Adjust for array members that fail
    )

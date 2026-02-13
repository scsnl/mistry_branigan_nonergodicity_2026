"""Run first-level fMRI GLMs."""


import sys
import datetime
from pathlib import Path
sys.path.append(str([p for p in Path(__file__).resolve().parents if p.name=='scripts'][0]))
from paths import SCRIPTS_DIR
sys.path.append(str(SCRIPTS_DIR/'utilities'))
sys.path.append(str(SCRIPTS_DIR/'taskfmri'/'2_design'))
from submit import submit_individualstats
from run_design_pradIR import first_level_models,sub_list_name
from run_individualstats import get_flm_fit_specs


if __name__ == '__main__':

    # ---------------------------------
    #     FIRST-LEVEL MODELS TO FIT    
    # ---------------------------------
    # Each dict specifies a first-level model to run and contrasts to save for 
    # it.
    first_level_models = get_flm_fit_specs(first_level_models)

    # ----------------------
    #     JOB PARAMETERS     
    # ----------------------
    array_length = 150
    time_days = 1 # Expected to take 5 hours
    time_hours = 0
    cpus_per_task = 3
    mem_per_cpu = 4
    
    now = datetime.datetime.now()
    start_time = (
        f'{now.year}_{now.month}_{now.day}' if now.month > 9 
        else f'{now.year}_0{now.month}_{now.day}'
    )
    job_name = f'{start_time}_indiv_pradIR'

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
        partition='normal,owners'
    )

"""Run aggregation of first-level fMRI GLM results."""


import sys 
import datetime
from pathlib import Path
sys.path.append(str([p for p in Path(__file__).resolve().parents if p.name=='scripts'][0]))
from paths import SCRIPTS_DIR
sys.path.append(str(SCRIPTS_DIR/'taskfmri'/'2_design'))
sys.path.append(str(SCRIPTS_DIR/'taskfmri'/'3_individualstats'))
sys.path.append(str(SCRIPTS_DIR/'utilities'))
from run_design import first_level_models
from run_individualstats import get_flm_fit_specs
from submit import submit_groupstats_one_sample_WB


if __name__ == '__main__':

    # --------------------
    #     SUBJECT LIST    
    # --------------------                                       
    sub_list_name = 'nb_4423'


    # ----------------------------------
    #     SECOND-LEVEL MODELS TO FIT    
    # ----------------------------------                   
    second_level_models = get_flm_fit_specs(first_level_models)


    # ----------------------
    #     JOB PARAMETERS     
    # ----------------------
    time_days = 0
    time_hours = 4
    cpus_per_task = 1
    mem_per_cpu = 80
    array_length = 10


    now = datetime.datetime.now()
    start_time = (
        f'{now.year}_{now.month}_{now.day}' if now.month > 9 
        else f'{now.year}_0{now.month}_{now.day}'
    )
    job_name = f'{start_time}_group_1s_WB'
    submit_groupstats_one_sample_WB(
        sub_list_name=sub_list_name,
        second_level_models=second_level_models,
        start_time=start_time,
        array_length=array_length,
        time_days=time_days, 
        time_hours=time_hours, 
        cpus_per_task=cpus_per_task, 
        mem_per_cpu=mem_per_cpu, 
        job_name=job_name, 
        argv=sys.argv
    )

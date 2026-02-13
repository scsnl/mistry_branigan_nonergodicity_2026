"""Makes design matrices for first-level fMRI GLMs.

Naming conventions for models / design matrices:
  First-level model names: intercepts[-modulator-...-modulator]
  Intercepts: See function get_model_trial_types in design.py
  Modulators: See function get_pmods in design.py
"""


# --------------------
#     SUBJECT LIST    
# --------------------  
sub_list_name = 'nb_4423'


# ------------------------------------------------------
#     FIRST-LEVEL MODELS TO MAKE DESIGN MATRICES FOR    
# ------------------------------------------------------
# Each point in the grid of intercepts and parametric modulators defines a 
# first-level model.
first_level_models = [
    dict(
        intercept = ['all'],
        pmod_names = [
            [],
        ]
    ),
    dict(
        intercept = ['g_s'],
        pmod_names = [
            [],
            ['ts_ssrt_s'], # SSRT
            ['sd_s'], # Probability of proactivity
            ['tauG_s'], # Proactive delaying
            ['rg_rt_s',], # Go reaction time
        ]
    ),
    dict(
        intercept = ['task'],
        pmod_names = [
            [],
        ]
    ),
]


# ----------------------
#     JOB PARAMETERS     
# ----------------------
array_length = 40
time_days = 0
time_hours = 1
cpus_per_task = 1
mem_per_cpu = 8


if __name__ == '__main__':

    import datetime
    import sys
    sys.path.append('/oak/stanford/groups/menon/projects/branigan/'
                    '2023_abcd_glm/scripts/utilities')
    from submit import submit_design
    
    now = datetime.datetime.now()
    start_time = (
        f'{now.year}_{now.month}_{now.day}' if now.month > 9 
        else f'{now.year}_0{now.month}_{now.day}'
    )
    job_name = f'{start_time}_design'

    submit_design(
        sub_list_name=sub_list_name, 
        first_level_models=first_level_models, 
        array_length=array_length, 
        time_days=time_days, 
        time_hours=time_hours,
        cpus_per_task=cpus_per_task,
        mem_per_cpu=mem_per_cpu, 
        job_name=job_name, 
        argv=sys.argv,
        partition='normal,owners'
    )
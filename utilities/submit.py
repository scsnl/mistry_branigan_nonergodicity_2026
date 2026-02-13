"""Helper functions for submitting jobs on Stanford's Sherlock cluster."""


import subprocess
from os import getenv


def sbmit(*, o, e, J, path, 
          part='menon,normal,owners', a='0', c=1, mem_per_cpu='4G', t='1-0',args=None):
    if getenv('SLURM_ARRAY_TASK_ID') is None:
        if args is None:
            python_run = path
        else:
            python_run = f"{path} {' '.join(args)}"
        command = (
            'source /home/users/branigan/miniconda3/bin/activate /home/users/branigan/miniconda3/envs/ni2;'
            f'sbatch -p {part} -a {a} '
            f'-c {c} --mem-per-cpu {mem_per_cpu} -t {t} -o {o} -e {e} -J {J} '
            f'--wrap="python {python_run}"')
        subprocess.run(command,shell=True,check=True)
        return True
    else:
        return False


def submit(script_path, output_path, *script_args, job_name='sbatch', 
           array_length=1, time_days=1, time_hours=0, cpus_per_task=1, 
           mem_per_cpu=4, dependency=None, custom_array=None, 
           partition='normal,owners'):
    if custom_array is None:
        command = (
            'source /home/users/branigan/miniconda3/bin/activate /home/users/branigan/miniconda3/envs/ni2;'
            'sbatch '
            f'--job-name={job_name} '
            f'--output={output_path}/%x_%A_%a.out '
            f'--error={output_path}/%x_%A_%a.err '
            f'--time={time_days}-{time_hours} '
            f'--partition={partition} '
            f'--array=0-{array_length-1} '
            f'--ntasks=1 '
            f'--cpus-per-task={cpus_per_task} '
            f'--mem-per-cpu={mem_per_cpu}G '
            f'--wrap="python {script_path} {" ".join(script_args)}"'
        )
    else:
        command = (
            'source /home/users/branigan/miniconda3/bin/activate /home/users/branigan/miniconda3/envs/ni2;'
            'sbatch '
            f'--job-name={job_name} '
            f'--output={output_path}/%x_%A_%a.out '
            f'--error={output_path}/%x_%A_%a.err '
            f'--time={time_days}-{time_hours} '
            f'--partition={partition} '
            f'--array={custom_array} '
            f'--ntasks=1 '
            f'--cpus-per-task={cpus_per_task} '
            f'--mem-per-cpu={mem_per_cpu}G '
            f'--wrap="python {script_path} {" ".join(script_args)}"'
        )
    if dependency is not None:
        command = f'{command} --dependency={dependency}'
    subprocess.run(command,shell=True,check=True)


def get_dependency(argv):
    if len(argv) == 1:
        return None
    elif len(argv) == 2:
        return argv[1]
    else:
        assert False, 'run takes at most one command line argument.'


def submit_design(*, sub_list_name, first_level_models, array_length,
                  time_days, time_hours, cpus_per_task, mem_per_cpu, job_name, 
                  argv, **kwargs):
    """Handle submitting design."""
    
    script_path = ('/oak/stanford/groups/menon/projects/branigan/'
                   '2023_abcd_glm/scripts/taskfmri/2_design/design.py')
    output_path = ('/oak/stanford/groups/menon/projects/branigan/'
                   '2023_abcd_glm/jobs/design')
    sub_list_path = ('/oak/stanford/groups/menon/projects/branigan/'
                     f'2023_abcd_glm/data/subjectlist/{sub_list_name}.csv')

    submit(
        script_path, 
        output_path, 
        sub_list_path, 
        rf'\"{first_level_models}\"',
        array_length=array_length, 
        time_days=time_days, 
        time_hours=time_hours, 
        cpus_per_task=cpus_per_task,
        mem_per_cpu=mem_per_cpu,
        job_name=job_name,
        dependency=get_dependency(argv),
        **kwargs
    )


def submit_individualstats(*, sub_list_name, first_level_models, array_length, 
                           time_days, time_hours, cpus_per_task, mem_per_cpu, 
                           job_name, argv, **kwargs):
    """Handle submitting individualstats."""

    script_path = ('/oak/stanford/groups/menon/projects/branigan/'
                   '2023_abcd_glm/scripts/taskfmri/3_individualstats/'
                   'individualstats.py')
    output_path = ('/oak/stanford/groups/menon/projects/branigan/'
                   '2023_abcd_glm/jobs/individualstats')
    sub_list_path = ('/oak/stanford/groups/menon/projects/branigan/'
                    f'2023_abcd_glm/data/subjectlist/{sub_list_name}.csv')
    
    submit(
        script_path, 
        output_path, 
        sub_list_path, 
        rf'\"{first_level_models}\"',
        array_length=array_length, 
        time_days=time_days, 
        time_hours=time_hours, 
        cpus_per_task=cpus_per_task,
        mem_per_cpu=mem_per_cpu,
        job_name=job_name,
        dependency=get_dependency(argv),
        **kwargs
    )


def submit_groupstats_one_sample(*, sub_list_name, 
                                 second_level_models, start_time,
                                 array_length, time_days, time_hours, 
                                 cpus_per_task, mem_per_cpu, job_name, argv):
    """Handle submitting groupstats with one sample analysis."""

    script_path = ('/oak/stanford/groups/menon/projects/branigan/'
                   '2023_abcd_glm/scripts/taskfmri/4_groupstats/'
                   'groupstats_one_sample.py')
    output_path = ('/oak/stanford/groups/menon/projects/branigan/'
                   '2023_abcd_glm/jobs/groupstats')
    sub_list_path = ('/oak/stanford/groups/menon/projects/branigan/'
                    f'2023_abcd_glm/data/subjectlist/{sub_list_name}.csv')
    
    submit(
        script_path, 
        output_path, 
        sub_list_name, 
        sub_list_path, 
        rf'\"{second_level_models}\"',
        start_time, 
        array_length=array_length, 
        time_days=time_days,
        time_hours=time_hours, 
        cpus_per_task=cpus_per_task, 
        mem_per_cpu=mem_per_cpu, 
        job_name=job_name,
        dependency=get_dependency(argv)
    )


def submit_groupstats_one_sample_WB(*, sub_list_name, 
                                 second_level_models, start_time,
                                 array_length, time_days, time_hours, 
                                 cpus_per_task, mem_per_cpu, job_name, argv):
    """Handle submitting groupstats with one sample analysis on whole brain."""

    script_path = ('/oak/stanford/groups/menon/projects/branigan/'
                   '2023_abcd_glm/scripts/taskfmri/4_groupstats/'
                   'groupstats_one_sample_WB.py')
    output_path = ('/oak/stanford/groups/menon/projects/branigan/'
                   '2023_abcd_glm/jobs/groupstats')
    sub_list_path = ('/oak/stanford/groups/menon/projects/branigan/'
                    f'2023_abcd_glm/data/subjectlist/{sub_list_name}.csv')
    
    submit(
        script_path, 
        output_path, 
        sub_list_name, 
        sub_list_path, 
        rf'\"{second_level_models}\"',
        start_time, 
        array_length=array_length, 
        time_days=time_days,
        time_hours=time_hours, 
        cpus_per_task=cpus_per_task, 
        mem_per_cpu=mem_per_cpu, 
        job_name=job_name,
        dependency=get_dependency(argv)
    )


def submit_groupstats_two_sample(*, sub_list_name, second_level_models, 
                                 start_time, 
                                 array_length, time_days, time_hours, 
                                 cpus_per_task, mem_per_cpu, job_name, argv):
    """Handle submitting groupstats with two sample analysis."""

    script_path = ('/oak/stanford/groups/menon/projects/branigan/'
                   '2023_abcd_glm/scripts/taskfmri/4_groupstats/'
                   'groupstats_two_sample.py')
    output_path = ('/oak/stanford/groups/menon/projects/branigan/'
                   '2023_abcd_glm/jobs/groupstats')
    sub_list_path = ('/oak/stanford/groups/menon/projects/branigan/'
                    f'2023_abcd_glm/data/subjectlist/{sub_list_name}.csv')
    
    submit(
        script_path, 
        output_path, 
        sub_list_name, 
        sub_list_path, 
        rf'\"{second_level_models}\"', 
        start_time,
        array_length=array_length, 
        time_days=time_days,
        time_hours=time_hours, 
        cpus_per_task=cpus_per_task, 
        mem_per_cpu=mem_per_cpu, 
        job_name=job_name,
        dependency=get_dependency(argv)
    )
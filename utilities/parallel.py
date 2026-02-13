"""Helper function for parallelizing with a job array (e.g., over subjects)."""


from os import getenv

def get_job(total_parallel_units):
    """Allocate unit indices to the job array member.
    
    Args:
        total_parallel_units: e.g., total number of subjects over which we are
          parallelizing.
    """
    if getenv('SLURM_ARRAY_TASK_MIN') is not None:
        assert int(getenv('SLURM_ARRAY_TASK_MIN'))==0
        cpu_index = int(getenv('SLURM_ARRAY_TASK_ID'))
        total_cpus = int(getenv('SLURM_ARRAY_TASK_MAX')) + 1
        return list(range(cpu_index, total_parallel_units, total_cpus))
    return list(range(total_parallel_units))
  
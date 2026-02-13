"""Run permutations.ipynb noninteractively."""


import subprocess
import sys
sys.path.append(sys.argv[0][:sys.argv[0].find('scripts')+7])
from paths import JOBS_DIR


def main():
    o = JOBS_DIR/r'groupstats/%x_%A_%a.out'
    e = JOBS_DIR/r'groupstats/%x_%A_%a.err'
    J = 'permutations'
    notebook_path = '/oak/stanford/groups/menon/projects/branigan/2023_abcd_glm/scripts/taskfmri/5_more_second_level/permutations.ipynb'
    command = (
        'sbatch -p menon,normal,owners -n 1 -c 1 -t 0-6 --mem=64G '
        f'-o {o} -e {e} -J {J} '
        '--wrap='
        '"source /home/users/branigan/miniconda3/bin/activate /home/users/branigan/miniconda3/envs/ni2;'
        f'jupyter nbconvert --to notebook --execute --inplace {notebook_path}"'
    )
    subprocess.run(command,shell=True,check=True)


if __name__=='__main__':
    main()
    
"""Backup this project's key results to Box."""


import sys
from subprocess import run
sys.path.append(__file__[:__file__.find('scripts')+7])
from paths import RESULTS_DIR,JOBS_DIR
from submit import sbmit


BOX_DIR = 'box:Nicholas Branigan/2023 ABCD SST fMRI/7. data scripts and results'


def backup_results():
    cmd = f"ml rclone; rclone sync --progress '{RESULTS_DIR}/taskfmri/groupstats/2024_05_13' '{BOX_DIR}/results/groupstats/2024_05_13'"
    run(cmd, shell=True, check=True)


if __name__=='__main__':
    SUBMIT_MODE = sbmit(
        o=rf'{JOBS_DIR}/misc/%x_%A_%a.out',
        e=rf'{JOBS_DIR}/misc/%x_%A_%a.err',
        J='backup_results_to_box',
        path=__file__,
        t='2-0',
        c=1,
        part='normal',
    )
    if not SUBMIT_MODE:
        backup_results()

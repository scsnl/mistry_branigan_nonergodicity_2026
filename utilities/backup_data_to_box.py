"""Backup this project's data directory to Box."""


import sys
from subprocess import run
sys.path.append(__file__[:__file__.find('scripts')+7])
from paths import DATA_DIR


BOX_DIR = 'box:Nicholas Branigan/2023 ABCD SST fMRI/7. data scripts and results'


def backup_data():
    cmd = f"ml rclone; rclone sync '{DATA_DIR}' '{BOX_DIR}/data' --interactive"
    run(cmd, shell=True, check=True)


if __name__=='__main__':
    backup_data()

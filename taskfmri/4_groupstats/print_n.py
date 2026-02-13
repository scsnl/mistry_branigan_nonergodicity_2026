"""Print sample sizes for the control models."""


import sys
from pathlib import Path
sys.path.append(str([p for p in Path(__file__).resolve().parents if p.name=='scripts'][0]))
import numpy as np

from paths import RESULTS_GROUPSTATS_DIR 

# Check groupstats!
GROUPSTATS_DATE = '2025_08_29'

def main():
    print('PRAD IR')
    for i in ['ts_pradIR_ssrt_s', 'pradIR_sd_s', 'pradIR_tauG_s']:
        print(i, np.load(RESULTS_GROUPSTATS_DIR/GROUPSTATS_DATE/'nb_4423-pradIR_3478'/f'g_s-{i}'/f'{i}'/'results-Shirer_networks.npz')['incl_subs'].shape[0])
    print('PRAD G')
    for i in ['ts_pradG_ssrt_s', 'pradG_sd_s', 'pradG_tauG_s']:
        print(i, np.load(RESULTS_GROUPSTATS_DIR/GROUPSTATS_DATE/'nb_4423-pradG_3913'/f'g_s-{i}'/f'{i}'/'results-Shirer_networks.npz')['incl_subs'].shape[0])
    print('RVM')
    for i in ['ts_rvm_ssrt_s',]:
        print(i, np.load(RESULTS_GROUPSTATS_DIR/GROUPSTATS_DATE/'nb_4423-rvm_3998'/f'g_s-{i}'/f'{i}'/'results-Shirer_networks.npz')['incl_subs'].shape[0])


if __name__=='__main__':
    main()

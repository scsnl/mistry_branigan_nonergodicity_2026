"""Tests for npz_rip_cog_behav.py.
"""


import sys
from pathlib import Path
import numpy as np
from tqdm import tqdm
sys.path.append(str([p for p in Path(__file__).resolve().parents if p.name=='scripts'][0]))


from paths import DATA_DIR


FROM = DATA_DIR/'behavior'
REF_DATE = '2025-08-27'


def test_output():
    for file in tqdm(list(Path(FROM/REF_DATE).iterdir())):
        ref = np.load(file)
        current = np.load(file.parent.parent/file.name)
        for sub in ref.files:
            assert np.allclose(ref[sub], current[sub], equal_nan=True)
        print(f'✓ {file.name}')


if __name__=='__main__':
    test_output()

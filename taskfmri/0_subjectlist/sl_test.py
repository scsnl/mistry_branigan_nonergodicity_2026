"""Unit tests for sl.py"""


import sys
from pathlib import Path
import pandas as pd
sys.path.append(str([p for p in Path(__file__).resolve().parents if p.name=='scripts'][0]))
from paths import DATA_DIR


FROM = DATA_DIR/'subjectlist'
REF_DATE = '2025-08-28'


def test_sl_output():
    for file in Path(FROM/REF_DATE).iterdir():
        ref = pd.read_csv(file)
        current = pd.read_csv(file.parent.parent/file.name)
        pd.testing.assert_frame_equal(current, ref)
        print(f'✓ {file.name}')


if __name__=='__main__':
    test_sl_output()

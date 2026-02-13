"""
Add to Python path...

In a script:
import sys
from pathlib import Path
sys.path.append(str([p for p in Path(__file__).resolve().parents if p.name=='scripts'][0]))

In a jupyter notebook:
import sys
from pathlib import Path
sys.path.append(str([p for p in [Path.cwd()]+list(Path.cwd().parents) if p.name=='scripts'][0]))
"""


from pathlib import Path

SCRIPTS_DIR = Path(__file__).parent
RESULTS_DIR = SCRIPTS_DIR.parent/'results'
DATA_DIR = SCRIPTS_DIR.parent/'data'
JOBS_DIR = SCRIPTS_DIR.parent/'jobs'

SCRIPTS_PLOTTING_DIR = SCRIPTS_DIR/'taskfmri'/'6_plotting'
SCRIPTS_GROUPSTATS_DIR = SCRIPTS_DIR/'taskfmri'/'4_groupstats'
SCRIPTS_UTILS_DIR = SCRIPTS_DIR/'utilities'

RESULTS_GROUPSTATS_DIR = RESULTS_DIR/'taskfmri'/'groupstats'
RESULTS_MSL_DIR = RESULTS_DIR/'taskfmri'/'more_second_level'
RESULTS_PLOTTING_DIR = RESULTS_DIR/'taskfmri'/'plotting'

DATA_SL_DIR = DATA_DIR/'subjectlist'

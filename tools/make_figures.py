"""Make every figure used in the lessons.

Usage, from the repository root:

    python tools/make_figures.py            # every unit
    python tools/make_figures.py 1 7        # units 1 and 7

Each unit has a script tools/figures/unitNN.py. A figure that shows a lab's
results reads them from labs/results/, so run tools/build_labs.py first.
"""

import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def main():
    wanted = {int(a) for a in sys.argv[1:]}
    for script in sorted((HERE / "figures").glob("unit*.py")):
        n = int(script.stem[4:])
        if wanted and n not in wanted:
            continue
        runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()

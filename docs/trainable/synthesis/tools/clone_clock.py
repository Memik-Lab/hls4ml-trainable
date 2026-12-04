"""Copy a project of ``make_designs.py`` with another clock period.

    python clone_clock.py SRC DST CLOCK_NS

Only ``project.tcl`` (the tcl files read the period from it) and ``design.json`` differ; the results of earlier runs
are not copied."""

import json
import re
import shutil
import sys
from pathlib import Path


def main(src, dst, clock):
    src, dst = Path(src), Path(dst)
    skip = shutil.ignore_patterns('*_prj', 'csynth*.log', 'status*.json', 'attempt1-*', 'logs', '*.rpt')
    shutil.copytree(src, dst, ignore=skip)
    tcl = (dst / 'project.tcl').read_text()
    (dst / 'project.tcl').write_text(re.sub(r'set clock_period [\d.]+', f'set clock_period {clock}', tcl))
    design = json.loads((dst / 'design.json').read_text())
    design['clock_ns'] = float(clock)
    design['cloned_from'] = src.resolve().name
    (dst / 'design.json').write_text(json.dumps(design, indent=1))


if __name__ == '__main__':
    main(*sys.argv[1:4])

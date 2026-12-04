"""The training test bench under the csim of the real Vitis HLS (``vitis-run``), for the cross-check with the host g++ csim.

The test bench of a project (``<project>_train.cpp``) is a stand-alone program. The host csim builds it with the compiler of
the environment (``hls4ml.trainable.build``); this runs the same program as the test bench of a Vitis HLS project and lets
the tool compile and run it (``csim_design``). Nothing here chooses or changes a compiler, a library path or a license
setting: the tool runs in the environment it is started in, and the compiler it reports using is read back from its log.

The project is the one hls4ml wrote for the Vitis backend. The test bench is the only source file (the weight arrays are
defined in the headers the test bench includes, so the design file ``firmware/<project>.cpp`` would define them a second
time); the weights are copied next to the executable by ``add_files -tb``, as in hls4ml's own tcl; the data and the dumps
are given as absolute paths. No synthesis.
"""

import fcntl
import re
import shutil
import subprocess
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

TCL = """# csim of the training test bench with vitis-run (written by test/pytest/trainable_vitis_csim.py)
set tcldir [file dirname [file normalize [info script]]]
cd $tcldir
source project.tcl
open_project -reset ${{project_name}}_train_prj
set_top ${{project_name}}
add_files -tb ${{project_name}}_train.cpp -cflags "-std=c++14 -I${{tcldir}}/firmware"
add_files -tb firmware/weights
open_solution -reset solution1
set_part $part
create_clock -period $clock_period -name default
csim_design -argv "{arguments}"
exit
"""

LOCK = Path(tempfile.gettempdir()) / 'hls4ml-trainable-vitis-csim.lock'


def vitis_run():
    """The vitis-run of the environment, or None."""
    return shutil.which('vitis-run')


@contextmanager
def one_at_a_time():
    """Vendor runs one at a time (several test processes may be running): a lock file in the temporary directory."""
    with open(LOCK, 'w') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def redacted(text):
    """A log text without what must not travel: user and host names, license servers, e-mail-like and host-like words."""
    text = re.sub(r"(for user )'[^']*'( on host )'[^']*'", r"\1'<user>'\2'<host>'", text)
    text = re.sub(r'[0-9]+@[A-Za-z0-9._-]+', '<redacted>', text)
    return re.sub(r'\b[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)*\.(com|edu|org|net|local|lan|int)\b', '<host>', text)


def vendor_csim(project, out, **arguments):
    """Run the training test bench of ``project`` under vitis-run's csim; the dumps go to ``out``.

    Returns {'seconds': wall time of the whole vitis-run, 'csim_seconds': what the tool reports for csim_design,
    'compiler': the compiler the tool says it launches, 'log': path of the log}. Raises AssertionError with the redacted
    tail of the log if the tool fails.
    """
    project = Path(project).resolve()
    arguments = {**arguments, 'out': str(Path(out).resolve()), 'data': str(project / 'tb_data')}
    text = TCL.format(arguments=' '.join(f'{key}={value}' for key, value in arguments.items()))
    (project / 'train_csim.tcl').write_text(text)
    log = project / 'vendor_csim.log'
    with one_at_a_time():
        started = time.time()
        with open(log, 'w') as stream:
            result = subprocess.run(
                [vitis_run(), '--mode', 'hls', '--tcl', 'train_csim.tcl'],
                cwd=project,
                stdout=stream,
                stderr=subprocess.STDOUT,
            )
        seconds = time.time() - started
    content = log.read_text()
    assert result.returncode == 0 and 'CSim done with 0 errors' in content, redacted('\n'.join(content.splitlines()[-40:]))
    compiler = re.search(r'CSIM will launch (\w+) as the compiler', content)
    elapsed = re.search(r'Finished Command csim_design Elapsed time: (\d+):(\d+):(\d+)', content)
    csim_seconds = int(elapsed[1]) * 3600 + int(elapsed[2]) * 60 + int(elapsed[3]) if elapsed else None
    return {'seconds': seconds, 'csim_seconds': csim_seconds, 'compiler': compiler[1] if compiler else None, 'log': log}


def differing_files(first, second):
    """The files under ``first`` that are missing or different under ``second`` (byte for byte), and how many there are."""
    import filecmp

    first, second = Path(first), Path(second)
    files = [path.relative_to(first) for path in sorted(first.rglob('*')) if path.is_file()]
    different = [
        str(name)
        for name in files
        if not (second / name).exists() or not filecmp.cmp(first / name, second / name, shallow=False)
    ]
    extra = [
        path.relative_to(second)
        for path in second.rglob('*')
        if path.is_file() and not (first / path.relative_to(second)).exists()
    ]
    return different + [f'(only in the second) {name}' for name in extra], len(files)

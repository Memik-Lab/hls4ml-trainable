"""Run csynth of one project written by ``make_designs.py`` under ``vitis-run``, niced, with a wall-clock limit and a
memory watch.

    python run_csynth.py PROJECT [--variant forward|noupdate|update] [--minutes 90] [--gb 48]

The tool is found through the environment (``vitis-run`` on PATH) and runs in the environment it is started in:
nothing here chooses a module, a path or a license setting. The tool and everything it started are killed when the
project has run for more than ``--minutes`` or the processes use more than ``--gb`` GB of memory (the record says
``killed``: a cap-hit). Writes ``csynth.log`` (the tool's own log: it can name hosts and users, so it stays in the
project folder) and ``status.json`` in the project; with ``--variant`` the files are ``csynth-<variant>.log`` and
``status-<variant>.json``."""

import argparse
import datetime
import json
import os
import resource
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

NICE = 10


def process_table():
    """{pid: (parent, resident kB)} of the processes of the machine."""
    out = subprocess.run(['ps', '-eo', 'pid=,ppid=,rss='], capture_output=True, text=True).stdout.split('\n')
    return {
        int(fields[0]): (int(fields[1]), int(fields[2])) for fields in (line.split() for line in out) if len(fields) == 3
    }


def tree(root, table):
    """``root`` and all its descendants."""
    children = {}
    for pid, (parent, _) in table.items():
        children.setdefault(parent, []).append(pid)
    found, stack = [], [root]
    while stack:
        pid = stack.pop()
        found.append(pid)
        stack += children.get(pid, [])
    return found


def tree_rss_gb(root):
    table = process_table()
    return sum(table[pid][1] for pid in tree(root, table) if pid in table) / 1024 / 1024


def kill_tree(root):
    for pid in reversed(tree(root, process_table())):
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('project')
    parser.add_argument('--variant', default='')
    parser.add_argument('--minutes', type=float, default=90)
    parser.add_argument('--gb', type=float, default=48)
    args = parser.parse_args()

    project = Path(args.project).resolve()
    suffix = f'-{args.variant}' if args.variant else ''
    tcl = f'train_csynth_{args.variant}.tcl' if args.variant else (project / 'run.tcl').read_text().strip()
    tool = shutil.which('vitis-run')
    if tool is None:
        sys.exit('vitis-run is not on PATH: load the environment that provides Vitis HLS')
    status_file = project / f'status{suffix}.json'
    status_file.write_text(json.dumps({'state': 'running', 'started': time.time()}))

    started = time.time()
    started_utc = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')
    load_start = list(os.getloadavg())
    peak_gb, state = 0.0, 'finished'
    command = ['nice', '-n', str(NICE), tool, '--mode', 'hls', '--tcl', tcl]
    with open(project / f'csynth{suffix}.log', 'w') as log:
        process = subprocess.Popen(command, cwd=project, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        while process.poll() is None:
            time.sleep(20)
            used = tree_rss_gb(process.pid)
            peak_gb = max(peak_gb, used)
            if used > args.gb:
                state = f'killed: more than {args.gb:g} GB of memory'
            elif time.time() - started > args.minutes * 60:
                state = f'killed: more than {args.minutes:g} minutes'
            if state != 'finished':
                kill_tree(process.pid)
                break
        process.wait()
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    status = {
        'state': state,
        'exit_code': process.returncode,
        'seconds': round(time.time() - started),
        'started_utc': started_utc,
        'finished_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
        'cpu_user_seconds': round(usage.ru_utime),
        'cpu_system_seconds': round(usage.ru_stime),
        'peak_rss_gb_polled': round(peak_gb, 2),
        'peak_rss_gb_largest_process': round(usage.ru_maxrss / 1024 / 1024, 2),
        'load_average_at_start': load_start,
        'load_average_at_end': list(os.getloadavg()),
        'cpus': os.cpu_count(),
        'nice': NICE,
        'limit_minutes': args.minutes,
        'limit_gb': args.gb,
    }
    status_file.write_text(json.dumps(status))
    print(
        project.name + suffix, {key: status[key] for key in ('state', 'seconds', 'cpu_user_seconds', 'peak_rss_gb_polled')}
    )


if __name__ == '__main__':
    main()

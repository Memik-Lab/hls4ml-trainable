"""Read the csynth report of one project written by ``make_designs.py`` and run by ``run_csynth.py`` into one record.

    python collect.py PROJECT [PROJECT ...]            # prints the records as JSON

The record has the design (``design.json``), the cost of the run (``status.json``), the tool's numbers (the XML and the text
report: resources, estimated clock, slack, latency, the latency of each module), the phases the tool reports in its own log
(numbers and phase names only: the log is not copied) and the softmax table of the generated project.
"""

import json
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

PHASE = re.compile(
    r'Finished ([^:]+): CPU user time: ([\d.]+) seconds\. CPU system time: ([\d.]+) seconds\. '
    r'Elapsed time: ([\d.]+) seconds; current allocated memory: ([\d.]+) MB'
)
TOTAL = re.compile(
    r'Total CPU user time: ([\d.]+) seconds\. Total CPU system time: ([\d.]+) seconds\. '
    r'Total elapsed time: ([\d.]+) seconds; peak allocated memory: ([\d.]+) MB'
)
SIZE = re.compile(r"There were ([\d,]+) instructions in the design after the '([^']+)' phase")
MODULE_ROW = re.compile(r'^\s*\|(\s*)([+o*]) (\S+)\s*\|[^|]*\|[^|]*\|\s*([\d.e+-]+|-)\s*\|')
SLACK_ROW = re.compile(r'^\s*\|(\s*)([+o]) (\S+)\s*\|[^|]*\|\s*(-?[\d.]+)\s*\|')
TOPS = ('train_step', 'myproject')
KEYS = ('LUT', 'FF', 'DSP', 'BRAM_18K', 'URAM')


def text(node, path):
    found = node.find(path)
    return found.text.strip() if found is not None and found.text else None


def parse_log(log):
    """What the tool says about its own cost: its phases (elapsed seconds), the totals, the instructions it carried through
    the unrolling, and how many warnings it printed."""
    phases = [
        {
            'phase': m.group(1),
            'cpu_user_s': float(m.group(2)),
            'elapsed_s': float(m.group(4)),
            'allocated_mb': float(m.group(5)),
        }
        for m in PHASE.finditer(log)
    ]
    total = TOTAL.search(log)
    done = re.search(r'C/RTL SYNTHESIS COMPLETED IN (\d+)h(\d+)m(\d+)s', log)
    return {
        'phases': phases,
        'tool_cpu_user_s': float(total.group(1)) if total else None,
        'tool_cpu_system_s': float(total.group(2)) if total else None,
        'tool_elapsed_s': float(total.group(3)) if total else None,
        'tool_peak_allocated_mb': float(total.group(4)) if total else None,
        'csynth_command_seconds': int(done.group(1)) * 3600 + int(done.group(2)) * 60 + int(done.group(3)) if done else None,
        'instructions_after_phase': {m.group(2): int(m.group(1).replace(',', '')) for m in SIZE.finditer(log)},
        'warnings': len(re.findall(r'^WARNING:', log, re.M)),
    }


def module_latencies(report):
    """The modules directly under the top (``train_step`` or ``myproject``) in the synthesis summary: their latency in
    cycles, as the tool reports it (None where it reports none)."""
    rows = []
    for line in report.read_text(errors='replace').splitlines():
        match = MODULE_ROW.match(line)
        if match:
            rows.append((len(match.group(1)), match.group(2), match.group(3), match.group(4)))
    top_depth = next((depth for depth, kind, name, _ in rows if kind == '+' and name in TOPS), None)
    if top_depth is None:
        return []
    return [
        {'module': name, 'latency_cycles': None if latency == '-' else int(float(latency))}
        for depth, kind, name, latency in rows
        if depth == top_depth + 1 and kind == '+' and name not in TOPS
    ]


def top_slack(report):
    """The slack (ns) the tool reports for the top function and for its worst row: negative where the estimated clock
    does not meet the target minus the clock uncertainty."""
    top, worst = None, None
    for line in report.read_text(errors='replace').splitlines():
        match = SLACK_ROW.match(line)
        if not match:
            continue
        slack = float(match.group(4))
        if top is None and match.group(2) == '+':
            top = slack
        worst = slack if worst is None else min(worst, slack)
    return {'top': top, 'worst_row': worst}


def tool_versions():
    """The versions the tools print; the tools are found through the environment (PATH), nothing is looked up here."""
    versions = {}
    for name, command in (('vitis-run', ['vitis-run', '--version']), ('vitis_hls', ['vitis_hls', '-version'])):
        try:
            # in a scratch folder: vitis_hls writes a log file to the folder it is started in
            out = subprocess.run(command, capture_output=True, text=True, timeout=120, cwd=tempfile.gettempdir()).stdout
            versions[name] = ' '.join(line.strip() for line in out.splitlines() if 'v20' in line or 'Vitis' in line)[:160]
        except (OSError, subprocess.SubprocessError) as error:
            versions[name] = f'unknown ({type(error).__name__})'
    return versions


def softmax_of(project):
    """The generated softmax: table sizes (parameters.h) and the type that addresses the inverse table (defines.h)."""
    softmax = {}
    parameters, defines = project / 'firmware' / 'parameters.h', project / 'firmware' / 'defines.h'
    if parameters.exists():
        for key in ('exp_table_size', 'inv_table_size'):
            found = re.search(rf'static const unsigned {key} = (\d+);', parameters.read_text())
            softmax[key] = int(found.group(1)) if found else None
    if defines.exists():
        found = re.search(r'typedef (ap_u?fixed<[^>]*>) \w*inv_inp_t;', defines.read_text())
        softmax['inv_inp_t'] = found.group(1) if found else None
    return softmax


def collect(project, variant='', versions=None):
    """The record of one run: ``variant`` is '' (the top with the flags as ports) or forward, noupdate, update."""
    project = Path(project)
    suffix = f'-{variant}' if variant else ''
    record = json.loads((project / 'design.json').read_text())
    status_file, log_file = project / f'status{suffix}.json', project / f'csynth{suffix}.log'
    record['run'] = json.loads(status_file.read_text()) if status_file.exists() else {'state': 'not run'}
    record['variant'] = variant or None
    top = record['top'] + (f'_{variant}' if variant else '')
    if record['kind'] == 'train':
        solution = f'{variant or "train"}_prj'
    else:
        solution = 'myproject_prj'
    report = project / solution / 'solution1' / 'syn' / 'report' / f'{top}_csynth.xml'
    record['softmax'] = softmax_of(project)
    log = log_file.read_text(errors='replace') if log_file.exists() else ''
    record['csynth_finished'] = report.exists() and 'Finished Command csynth_design' in log
    if report.exists():
        root = ET.parse(report).getroot()
        performance = root.find('PerformanceEstimates')
        latency = performance.find('SummaryOfOverallLatency')
        resources, available = root.find('AreaEstimates/Resources'), root.find('AreaEstimates/AvailableResources')
        record['latency_cycles_min'] = text(latency, 'Best-caseLatency')
        record['latency_cycles_max'] = text(latency, 'Worst-caseLatency')
        record['latency_ns_min'] = text(latency, 'Best-caseRealTimeLatency')
        record['latency_ns_max'] = text(latency, 'Worst-caseRealTimeLatency')
        record['interval_min'] = text(latency, 'Interval-min')
        record['interval_max'] = text(latency, 'Interval-max')
        record['pipeline_type'] = text(latency, 'PipelineType')
        record['estimated_clock_ns'] = text(performance.find('SummaryOfTimingAnalysis'), 'EstimatedClockPeriod')
        record['target_clock_ns'] = text(root, 'UserAssignments/TargetClockPeriod')
        record['resources'] = {key: text(resources, key) for key in KEYS}
        record['available'] = {key: text(available, key) for key in KEYS}
        summary = report.with_name('csynth.rpt')
        if summary.exists():
            record['modules'] = module_latencies(summary)
            record['top_slack_ns'] = top_slack(summary)
    if log:
        record['tool_times'] = parse_log(log)
    record['tool_versions'] = versions if versions is not None else tool_versions()
    return record


if __name__ == '__main__':
    print(json.dumps([collect(path) for path in sys.argv[1:]], indent=1))

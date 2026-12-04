"""Collect the runs of the synthesis baseline into one JSON and one markdown file.

    python report.py --runs RUNS --out OUT

Reads the folders named in ``SETS`` under RUNS (those that exist and were run) through ``collect.py`` and writes
``OUT/synthesis-baseline.json`` (one record per design, precision, configuration, top and attempt) and
``OUT/synthesis-baseline.md`` (the same as tables). The fields are in the README next to this folder. The plugin commit of a
training top is the commit written by ``make_designs.py`` to ``checkout.json`` in its folder.
"""

import argparse
import json
import re
from pathlib import Path

import collect

# (configuration, attempt, folder under RUNS, note)
SETS = [
    ('plugin-defaults', 'first runs', 'projects', 'training top with the loader of the test bench stubbed in the wrapper'),
    ('plugin-defaults', 'final', 'projects-352b', 'ReuseFactor 1, Latency strategy'),
    ('fitting', 'Resource strategy', 'projects-fit-b864', 'Resource strategy, budget 864: training does not synthesize'),
    ('fitting', 'Latency strategy', 'projects-fitlat-b864', 'Latency strategy, budget 864'),
    ('fitting', 'Latency strategy, 12 ns', 'projects-fitlat-b864-clk12', 'the same at a 12 ns target'),
    (
        'fitting',
        'Latency strategy, softmax table 16384',
        'projects-fitlat-ts16384-b864',
        'the same with a 16384-entry softmax',
    ),
]
DESIGNS = ('mnist_mlp', 'jets_mlp', 'grid_cnn')
TOPS = {'': 'train-step', 'forward': 'train-forward', 'noupdate': 'train-no-update', 'update': 'train-with-update'}
IGNORED = {
    'HLS 200-101'
}  # the config_array_partition option that the Vitis version does not know (hls4ml wraps it in catch)
HEADER = [
    'design', 'precision', 'top', 'status', 'latency, tool-reported (cycles)', 'II',
    'derived cycles (sum of modules, upper bound)',
    'LUT', 'FF', 'DSP', 'BRAM18', 'est. clock (ns)', 'top slack (ns)', 'softmax table', 'wall s / CPU s / peak GB',
]  # fmt: skip


def parse_errors(log_path):
    """The message ids of the errors of a log (without the ignored one) and the first message, paths removed."""
    if not log_path.exists():
        return [], None
    ids, first = [], None
    for line in log_path.read_text(errors='replace').splitlines():
        match = re.match(r'^ERROR: \[([A-Z]+ \d+-\d+)\] (.*)', line)
        if match and match.group(1) not in IGNORED:
            if match.group(1) not in ids:
                ids.append(match.group(1))
            if first is None:
                first = re.sub(r'\(?/[^\s)]*\)?', '<path>', match.group(2))[:200]
    return ids, first


def percent(resources, available):
    return {
        key: round(100 * int(resources[key]) / int(available[key]), 1) if resources.get(key) and available.get(key) else None
        for key in resources
    }


def build(project, variant, configuration, attempt, commit, versions):
    record = collect.collect(project, variant, versions)
    suffix = f'-{variant}' if variant else ''
    run = record['run']
    if record['csynth_finished']:
        record['percent'] = percent(record['resources'], record['available'])
        over = [key for key, value in record['percent'].items() if value is not None and value > 100]
        record['does_not_fit'] = over
        record['status'] = 'does-not-fit' if over else 'completed'
        slack = (record.get('top_slack_ns') or {}).get('top')
        record['timing_met'] = None if slack is None else slack >= 0
    elif str(run.get('state', '')).startswith('killed'):
        record['status'] = 'cap-hit'
    elif run.get('state') == 'running':
        record['status'] = 'running'
    else:
        record['status'] = 'tool-error'
        record['message_ids'], record['first_message'] = parse_errors(project / f'csynth{suffix}.log')
    modules = record.get('modules') or []
    record['derived_cycles'] = (
        {'sum_of_module_latencies_upper_bound': sum(m['latency_cycles'] or 0 for m in modules)}
        if modules and record['kind'] == 'train'
        else None
    )
    record['top'] = 'inference' if record['kind'] == 'infer' else TOPS[variant]
    record.update(
        {
            'configuration': configuration,
            'attempt': attempt,
            'plugin_commit': commit if record['kind'] == 'train' else 'stock path (no plugin change)',
            'part': record.get('part', 'xczu7ev-ffvc1156-2-e'),
            'clock_ns': float(record.get('target_clock_ns') or record.get('clock_ns')),
        }
    )
    return record


def table_row(record):
    resources, percents, run = record.get('resources', {}), record.get('percent', {}), record['run']
    reported = (
        f'{record.get("latency_cycles_min")}-{record.get("latency_cycles_max")}'
        if record.get('latency_cycles_min') not in (None, 'undef')
        else 'none reported'
    )
    derived = (record.get('derived_cycles') or {}).get('sum_of_module_latencies_upper_bound')
    slack = (record.get('top_slack_ns') or {}).get('top')
    status = record['status'] + (f' ({", ".join(record["message_ids"])})' if record.get('message_ids') else '')
    if record.get('does_not_fit'):
        status += f' {record["does_not_fit"]}'
    memory = run.get('peak_rss_gb_polled', run.get('peak_gb', '-'))

    def cell(key):
        if resources.get(key) in (None, '') or percents.get(key) is None:
            return '-'
        return f'{resources[key]} ({percents[key]:.0f}%)'

    return [
        record['design'], record['precision'], record['top'], status, reported, str(record.get('interval_min') or '-'),
        '-' if derived is None else str(derived),
        cell('LUT'), cell('FF'), cell('DSP'), cell('BRAM_18K'),
        str(record.get('estimated_clock_ns') or '-'), '-' if slack is None else f'{slack:+.2f}',
        str((record.get('softmax') or {}).get('inv_table_size', '-')),
        f"{run.get('seconds', '-')} / {run.get('cpu_user_seconds', '-')} / {memory}",
    ]  # fmt: skip


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--runs', required=True, help='the folder that holds the project folders of the sets')
    parser.add_argument('--out', required=True, help='where the JSON and the markdown are written')
    args = parser.parse_args()
    runs, out = Path(args.runs), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    versions = collect.tool_versions()
    records = []
    lines = ['# Synthesis baseline', '', f'See README.md for the fields. Tools: {json.dumps(versions)}.', '']
    for configuration, attempt, folder, note in SETS:
        base = runs / folder
        if not base.exists():
            continue
        checkout = base / 'checkout.json'
        commit = json.loads(checkout.read_text()).get('commit', '')[:9] if checkout.exists() else 'unknown'
        rows = []
        for design in DESIGNS:
            for precision in ('p16', 'w8'):
                for kind in ('infer', 'train'):
                    project = base / f'{design}-{precision}-{kind}'
                    for variant in ('', 'forward', 'noupdate', 'update') if kind == 'train' else ('',):
                        status = project / (f'status-{variant}.json' if variant else 'status.json')
                        if project.exists() and status.exists():
                            records.append(build(project, variant, configuration, attempt, commit, versions))
                            rows.append(table_row(records[-1]))
        if rows:
            lines += [f'## {configuration}: {attempt} ({folder})', '', note, '', '| ' + ' | '.join(HEADER) + ' |']
            lines += ['|' + '---|' * len(HEADER), *('| ' + ' | '.join(row) + ' |' for row in rows), '']
    (out / 'synthesis-baseline.json').write_text(json.dumps({'tool_versions': versions, 'records': records}, indent=1))
    (out / 'synthesis-baseline.md').write_text('\n'.join(lines))
    print(f'{len(records)} records written to {out}')


if __name__ == '__main__':
    main()

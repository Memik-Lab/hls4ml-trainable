"""The trainable plugin is additive: every upstream file it modifies is listed in docs/trainable/UPSTREAM_FILES.md."""

import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
LIST = ROOT / 'docs' / 'trainable' / 'UPSTREAM_FILES.md'
BASE = 'trainable-base-e665fdcb5'


def _git(*args):
    return subprocess.run(['git', *args], capture_output=True, text=True, cwd=ROOT)


@pytest.mark.skipif(not (ROOT / '.git').exists(), reason='needs the git checkout')
def test_modified_upstream_files_are_listed():
    if _git('rev-parse', '--verify', '--quiet', BASE).returncode != 0:
        pytest.skip(f'tag {BASE} is not in this checkout')
    # the working tree against the base (not HEAD): a change and its entry in the list can then go into one commit and be
    # gated before it, as in a clean checkout the two are the same
    diff = _git('diff', '--name-status', '--no-renames', BASE)
    assert diff.returncode == 0, diff.stderr
    touched = [line.split('\t', 1)[1] for line in diff.stdout.splitlines() if line and line[0] != 'A']
    listed = set(re.findall(r'^\| `([^`]+)` \|', LIST.read_text(), flags=re.MULTILINE))
    missing = sorted(set(touched) - listed)
    assert not missing, f'upstream files changed but not listed in {LIST.relative_to(ROOT)}: {missing}'
    stale = sorted(listed - set(touched))
    assert not stale, f'listed but not changed: {stale}'

"""Exercise the documented Python entry point through a validation subprocess."""

import json
import os
from pathlib import Path
import subprocess
import sys


def test_reference_check_uses_its_own_checkout(tmp_path):
    root = Path(__file__).resolve().parents[1]
    # A different mbll on the caller's import path must not supply this calculation.
    (tmp_path / 'mbll.py').write_text('raise ImportError("wrong checkout")\n')
    output = tmp_path / 'results'
    subprocess.run(
        [sys.executable, str(root / 'tools/validate_reference.py'), 'square', '--out', str(output)],
        cwd=tmp_path,
        env={**os.environ, 'PYTHONPATH': str(tmp_path)},
        check=True,
    )
    result = json.loads((output / 'reference_results.json').read_text())
    assert result['square']['mbll_point_error_eV'] < 2e-11

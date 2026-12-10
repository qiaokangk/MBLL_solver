"""Run the MBLL solver directly from this checkout."""

from pathlib import Path
import sys

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parent / 'src'))
    from mbll.cli import main

    main(prog='python solver.py')

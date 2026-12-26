"""Start the background scheduler: python scripts/run_scheduler.py [--run-now]."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bidloom.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main(["run-scheduler", *sys.argv[1:]]))

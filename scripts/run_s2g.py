#!/usr/bin/env python3
"""Run the bundled spec-to-GDS CLI without changing the caller's working directory."""

from pathlib import Path
import sys


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "S2G" / "spec2gds"))
    from s2g.__main__ import main

    sys.exit(main())

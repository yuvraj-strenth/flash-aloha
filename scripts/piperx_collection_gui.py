#!/usr/bin/env python3
"""Launch the live PiperX data-collection visualization GUI.

Displays real-time SHM camera feeds alongside live graphs of the 6 PiperX
joint angles and linear gripper open/close width.
"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from visualization.piperx_collection_gui import main


if __name__ == '__main__':
    raise SystemExit(main())

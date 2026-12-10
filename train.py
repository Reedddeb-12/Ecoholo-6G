"""EcoHolo-6G — training entry point (thin wrapper).

Usage (from the project root):
    python train.py --mode week3
    python train.py --mode week4
See scripts/train_model.py for the full driver.
"""

import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

if __name__ == "__main__":
    sys.argv[0] = str(Path(__file__).resolve().parent
                      / "scripts" / "train_model.py")
    runpy.run_path(sys.argv[0], run_name="__main__")

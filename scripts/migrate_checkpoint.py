"""Convert an old-format LeRobot checkpoint to the current processor format.

`relia run` does this automatically; this script is for converting by hand.
Usage: python scripts/migrate_checkpoint.py --pretrained-path <hub id or dir> --output-dir <dir>
"""

import argparse
from pathlib import Path

from relia.robot.migrate import convert

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pretrained-path", required=True)
    p.add_argument("--output-dir", required=True)
    a = p.parse_args()
    print(f"converted -> {convert(a.pretrained_path, Path(a.output_dir))}")

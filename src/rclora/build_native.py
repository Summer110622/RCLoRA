"""Build the optional dependency-free Linux CPU reservoir kernel."""

import argparse
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("librclora_rc.so"))
    args = parser.parse_args()
    if not sys.platform.startswith("linux"):
        parser.error("The build helper currently supports Linux only")
    compiler = os.environ.get("CXX", "c++")
    src = Path(__file__).with_name("native") / "rc.cpp"
    subprocess.run([compiler, "-std=c++17", "-O3", "-shared", "-fPIC",
                    "-ffp-contract=off", str(src), "-o", str(args.output)], check=True)
    print(args.output.resolve())


if __name__ == "__main__":
    main()

"""Run one group's script with the same frozen dependencies as its tests."""
import argparse
from pathlib import Path
import runpy
import sys

from .task_isolation import FrozenDependencies


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=[f"G{i:02d}" for i in range(1, 23)])
    parser.add_argument("script", type=Path)
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    guard = FrozenDependencies(root, args.group)
    guard.install()
    previous = sys.argv
    sys.argv = [str(args.script), *args.arguments]
    try:
        runpy.run_path(str(args.script), run_name="__main__")
    finally:
        sys.argv = previous
        guard.close()


if __name__ == "__main__":
    main()

"""Download and freeze the BeyondArena pilot panel."""

import argparse
import time
from pathlib import Path

from TabTinker.benchmark.data import prepare_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--cache-dir", type=Path, default=Path("artifacts/beyondarena-cache")
    )
    args = parser.parse_args()
    started = time.perf_counter()
    manifest = prepare_manifest(args.output_dir, args.cache_dir)
    print(f"{manifest} ({time.perf_counter() - started:.2f} s preparation)")


if __name__ == "__main__":
    main()

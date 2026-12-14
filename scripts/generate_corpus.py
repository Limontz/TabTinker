"""Generate CPU-only synthetic episodes for NanoTabICL pretraining."""

import argparse
import json
from pathlib import Path

from TabTinker.prior.corpus import DEFAULT_SEED, generate_corpus


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tables", type=int, required=True)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    try:
        manifest = generate_corpus(args.output_dir, args.tables, seed=args.seed)
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

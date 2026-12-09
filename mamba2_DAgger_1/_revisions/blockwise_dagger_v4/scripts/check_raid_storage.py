"""Inspect the designated RAID; --probe permits one tiny verified own file."""
import argparse
import json
from pathlib import Path
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination', type=Path)
    parser.add_argument('--probe', action='store_true')
    parser.add_argument('--required-free-bytes', type=int, default=0)
    args = parser.parse_args(argv)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from orbit_policy.raid_storage import validate_raid
    result = validate_raid(args.destination, probe=args.probe, required_free_bytes=args.required_free_bytes)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


if __name__ == '__main__':
    main()

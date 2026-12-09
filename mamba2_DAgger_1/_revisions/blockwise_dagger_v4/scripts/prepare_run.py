"""Read-only configuration inspection. Does not draw cases or start jobs."""
from pathlib import Path
import argparse,sys

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path)
    args=parser.parse_args(argv)
    root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root))
    from orbit_policy.__main__ import main as inspect
    inspect(['inspect','--config',str(args.config or root/'configs/production_50s.json')])

if __name__=='__main__':main()

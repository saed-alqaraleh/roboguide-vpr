"""Start a new authorized-data regeneration run (GPU required; not archive replay)."""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('domain', choices=['indoor', 'seasonal'])
parser.add_argument('--data', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--weights', type=Path, required=True,
                    help='Trusted local Places365 ResNet-18 checkpoint')
args = parser.parse_args()
if args.output.exists():
    parser.error('Use a fresh output directory.')
if not args.data.is_dir() or not args.weights.is_file():
    parser.error('The dataset directory and trusted local checkpoint must exist.')
expected_sha256 = '2f4759217d470da2b803f8f66cd4488a066406b555a5fb95ee9a4663f9f05588'
if hashlib.sha256(args.weights.read_bytes()).hexdigest() != expected_sha256:
    parser.error('Checkpoint does not match the archived Places365 initialization SHA-256.')
config = json.loads((root/'configs'/f'{args.domain}.json').read_text())
sys.path.insert(0, str(root/'src'/args.domain))
if args.domain == 'indoor':
    config['local_pretrained_weights'] = str(args.weights.resolve())
    from fresh_experiment import run_worker
    run_worker(args.data, args.output, config, role='SINGLE')
else:
    from nordland_experiment import run_experiment
    shared = args.output/'shared'
    shared.mkdir(parents=True)
    shutil.copyfile(args.weights, shared/'places365_initialization.pth.tar')
    run_experiment(args.data, args.output, config, role='SINGLE')

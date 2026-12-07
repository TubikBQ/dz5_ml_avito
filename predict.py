"""Load a trained TIGER and recommend from a JSON array of item IDs."""
import argparse
import json
from pathlib import Path

import torch

from submission import TIGER


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=Path('checkpoints/tiger_selected.pt'))
    parser.add_argument('--history', required=True, help='JSON array, for example [1,2,3]')
    parser.add_argument('--k', type=int, default=10)
    parser.add_argument('--beam-size', type=int)
    args = parser.parse_args()
    history = json.loads(args.history)
    if not isinstance(history, list) or any(type(item) is not int for item in history):
        parser.error('history must be a JSON array of integer item IDs')
    if args.beam_size is not None and args.beam_size < 1:
        parser.error('beam size must be positive')
    model = TIGER.from_state(torch.load(args.checkpoint, weights_only=True, map_location='cpu'))
    if args.beam_size is not None:
        model.config.beam_size = args.beam_size
    print(json.dumps(model.recommend(history, args.k)))


if __name__ == '__main__':
    main()

"""Choose a beam width from validation JSON without opening the test split."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from submission import TIGER


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir', type=Path, default=Path('results'))
    parser.add_argument('--checkpoint', type=Path, default=Path('checkpoints/tiger.pt'))
    parser.add_argument('--selected-checkpoint', type=Path, default=Path('checkpoints/tiger_selected.pt'))
    args = parser.parse_args()
    candidates = [json.loads((args.results_dir / f'tiger_beam{beam}_val.json').read_text())
                  for beam in (10, 50)]
    comparable = [{k: v for k, v in record['config'].items() if k != 'beam_size'} for record in candidates]
    if comparable[0] != comparable[1] or candidates[0]['training_log'] != candidates[1]['training_log']:
        raise ValueError('variants must use the same trained network and differ only in beam size')
    selected = max(candidates, key=lambda record: (record['metrics']['val']['NDCG@10'],
                   record['metrics']['val']['Recall@10'], -record['config']['beam_size']))
    model = TIGER.from_state(torch.load(args.checkpoint, weights_only=True, map_location='cpu'))
    model.config.beam_size = selected['config']['beam_size']
    args.selected_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state(), args.selected_checkpoint)
    result = dict(criterion='max validation NDCG@10; then Recall@10; then smaller beam',
                  seed=selected['seed'], epochs=selected['epochs'], config=selected['config'],
                  validation_metrics=selected['metrics']['val'],
                  checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                  selected_checkpoint_sha256=hashlib.sha256(args.selected_checkpoint.read_bytes()).hexdigest(),
                  candidates=[dict(beam_size=r['config']['beam_size'], metrics=r['metrics']['val'])
                              for r in candidates])
    (args.results_dir / 'selection.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()

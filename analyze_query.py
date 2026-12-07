"""Reproduce one validation query and record its actual beam trajectory."""
import argparse
import json
from pathlib import Path

import torch

from run import load_data
from seq_baselines import load_baseline
from submission import TIGER


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--checkpoint', type=Path, default=Path('checkpoints/tiger_selected.pt'))
    parser.add_argument('--checkpoint-dir', type=Path, default=Path('checkpoints'))
    parser.add_argument('--query-index', type=int, default=0)
    parser.add_argument('--beam-size', type=int)
    parser.add_argument('--output', type=Path, default=Path('results/query_analysis.json'))
    args = parser.parse_args()
    catalog, _, examples = load_data(args.data_dir, ('val',))
    if not 0 <= args.query_index < len(examples['val']):
        parser.error('query index is outside the validation split')
    tiger = TIGER.from_state(torch.load(args.checkpoint, weights_only=True, map_location='cpu'))
    if args.beam_size is not None:
        tiger.config.beam_size = args.beam_size
    bert = load_baseline('bert4rec', args.checkpoint_dir, catalog)
    history, target = examples['val'][args.query_index]
    ranking, trace = tiger.recommend_with_trace(history, 10)
    bert_ranking = bert.recommend(history, 10)
    code = tiger.semantic_ids[target]
    steps = []
    for depth, beam in enumerate(trace, 1):
        codes = [row['code'] for row in beam]
        prefix = list(code[:depth])
        steps.append(dict(step=depth, target_prefix=prefix, survived=prefix in codes,
                          beam_rank=codes.index(prefix) + 1 if prefix in codes else None))
    report = dict(split='val', query_index=args.query_index, history_length=len(history),
                  history_last_10=history[-10:], target=target, target_code=code,
                  beam_size=tiger.config.beam_size, tiger_ranking=ranking, bert4rec_ranking=bert_ranking,
                  tiger_rank=ranking.index(target) + 1 if target in ranking else None,
                  bert4rec_rank=bert_ranking.index(target) + 1 if target in bert_ranking else None,
                  target_prefix_steps=steps, beam_trace=trace)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps({key: value for key, value in report.items() if key != 'beam_trace'}, indent=2))


if __name__ == '__main__':
    main()

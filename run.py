"""Evaluate a fitted or checkpoint-backed recommender on validation by default."""
import argparse
from collections import Counter
import json
import math
import hashlib
import platform
import time
from pathlib import Path
from typing import Protocol, Self

Catalog = dict[int, list[float]]
Examples = list[tuple[list[int], int]]


class Recommender(Protocol):
    def recommend(self, history: list[int], k: int) -> list[int]: ...


class Popularity:
    """Count train interactions, including repeats; break ties by numeric ID."""
    def fit(self, catalog: Catalog, histories: list[list[int]], epochs: int = 1) -> Self:
        counts = Counter(item for history in histories for item in history)
        self.ranked = sorted(catalog, key=lambda item: (-counts[item], item))
        return self

    def recommend(self, history: list[int], k: int) -> list[int]:
        return self.ranked[:k]


def load_data(directory: Path, splits: tuple[str, ...]) -> tuple[Catalog, list[list[int]], dict[str, Examples]]:
    def read(name: str):
        with (directory / f'{name}.json').open(encoding='utf-8') as stream:
            return json.load(stream)

    catalog = {int(item): features for item, features in read('catalog').items()}
    histories = list(read('train').values())

    def split(name: str) -> Examples:
        return [(history, target) for history, target in read(name)]

    return catalog, histories, {name: split(name) for name in splits}


def evaluate(model: Recommender, examples: Examples, catalog: Catalog | None = None) -> dict[str, float]:
    hits_by_rank = Counter()
    for query, (history, target) in enumerate(examples, start=1):
        ranked = model.recommend(history, k=10)
        if (not isinstance(ranked, list) or len(ranked) > 10
                or any(type(item) is not int for item in ranked)
                or len(set(ranked)) != len(ranked)):
            raise ValueError(f'query {query}: recommend must return a list of up to 10 distinct integer IDs')
        if catalog is not None and (len(ranked) != min(10, len(catalog))
                                    or any(item not in catalog for item in ranked)):
            raise ValueError(f'query {query}: recommend must return min(10, catalog size) catalog IDs')
        if target in ranked:
            hits_by_rank[1 + ranked.index(target)] += 1
    count = len(examples) or 1  # Empty splits report zeros.
    scores = {}
    for k in (5, 10):
        ranks = range(1, k + 1)
        scores[f'Recall@{k}'] = sum(hits_by_rank[r] for r in ranks) / count
        scores[f'NDCG@{k}'] = math.fsum(hits_by_rank[r] / math.log2(r + 1) for r in ranks) / count
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parent
    parser.add_argument('--model', choices=('baseline', 'tiger', 'bert4rec'), default='baseline')
    parser.add_argument('--data-dir', type=Path, default=root / 'data')
    parser.add_argument('--checkpoint-dir', type=Path, default=root / 'checkpoints')
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--split', choices=('val', 'test', 'both'), default='val')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--beam-size', type=int)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--save-checkpoint', type=Path)
    parser.add_argument('--load-checkpoint', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--predictions', type=Path)
    args = parser.parse_args()
    if args.threads < 1 or (args.beam_size is not None and args.beam_size < 1):
        parser.error('threads and beam size must be positive')
    import torch
    torch.set_num_threads(args.threads)
    splits = ('val', 'test') if args.split == 'both' else (args.split,)
    catalog, histories, queries = load_data(args.data_dir, splits)
    model: Recommender
    started = time.perf_counter()
    try:
        if args.model == 'bert4rec':
            from seq_baselines import load_baseline
            model = load_baseline(args.model, args.checkpoint_dir, catalog)
        elif args.model == 'tiger':
            from submission import TIGER
            if args.load_checkpoint:
                model = TIGER.from_state(torch.load(args.load_checkpoint, weights_only=True, map_location='cpu'))
                if model.ids != sorted(catalog):
                    raise ValueError('checkpoint catalog does not match input catalog')
                model.config.threads = args.threads
            else:
                model = TIGER(seed=args.seed)
                if hasattr(model, 'config'):
                    model.config.threads = args.threads
                    if args.beam_size is not None:
                        model.config.beam_size = args.beam_size
                model = model.fit(catalog, histories, epochs=args.epochs)
            if args.beam_size is not None:
                model.config.beam_size = args.beam_size
            if args.save_checkpoint:
                args.save_checkpoint.parent.mkdir(parents=True, exist_ok=True)
                torch.save(model.state(), args.save_checkpoint)
        else:
            model = Popularity().fit(catalog, histories)
        setup_seconds = time.perf_counter() - started
        scores, seconds, predictions = {}, {}, {}

        class Recorded:
            def recommend(self, history, k):
                ranking = model.recommend(history, k)
                rankings.append(ranking)
                return ranking

        for name, examples in queries.items():
            rankings = []
            evaluation_started = time.perf_counter()
            scores[name] = evaluate(Recorded(), examples, catalog)
            seconds[name] = time.perf_counter() - evaluation_started
            predictions[name] = rankings
    except NotImplementedError as exc:
        parser.exit(2, f'{args.model} is unfinished: {exc}\n')
    except ValueError as exc:
        parser.error(str(exc))
    if args.predictions:
        args.predictions.parent.mkdir(parents=True, exist_ok=True)
        args.predictions.write_text(json.dumps(predictions, allow_nan=False) + '\n', encoding='utf-8')
    if args.output:
        from dataclasses import asdict
        record = dict(model=args.model, seed=getattr(model, 'seed', None),
                      python=platform.python_version(), torch=str(torch.__version__),
                      device='cpu', threads=args.threads, setup_seconds=setup_seconds,
                      evaluation_seconds=seconds, metrics=scores,
                      queries={name: len(examples) for name, examples in queries.items()},
                      input_sha256={f'{name}.json': hashlib.sha256(
                          (args.data_dir / f'{name}.json').read_bytes()).hexdigest()
                          for name in ('catalog', 'train', *splits)})
        if args.model == 'tiger':
            record.update(config=asdict(model.config), epochs=model.epochs,
                          fit_seconds=model.fit_seconds, training_pairs=model.training_pairs,
                          tokenizer_stats=model.tokenizer_stats, training_log=model.training_log)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(record, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps(scores, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()

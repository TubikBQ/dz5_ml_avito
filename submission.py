"""RQ-VAE and Transformer generative retrieval over a catalog trie."""
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass
import math
import random
import sys
import time
from typing import Self

import torch
from torch import Tensor, nn
from torch.nn import functional as F

Code = tuple[int, ...]


def residual_quantize(x: Tensor, codebooks: Tensor) -> tuple[Tensor, Tensor]:
    """Quantize residuals; argmin resolves distance ties by the entry index."""
    if x.ndim != 2 or codebooks.ndim != 3 or x.shape[1] != codebooks.shape[2]:
        raise ValueError('expected x[N,D] and codebooks[L,K,D]')
    if not codebooks.shape[1]:
        raise ValueError('empty codebook')
    residual, total, codes = x, torch.zeros_like(x), []
    for book in codebooks:
        indices = (residual[:, None] - book[None]).square().sum(-1).argmin(-1)
        chosen = book[indices]
        codes.append(indices)
        total = total + chosen
        residual = residual - chosen
    indices = torch.stack(codes, 1) if codes else torch.empty((len(x), 0), dtype=torch.long, device=x.device)
    return indices, total


def make_semantic_ids(item_codes: dict[int, Code]) -> dict[int, Code]:
    groups = defaultdict(list)
    for item, code in item_codes.items():
        groups[tuple(code)].append(item)
    return {item: code + (position,) for code, items in groups.items()
            for position, item in enumerate(sorted(items))}


def _catalog_tree(valid_ids):
    codes = sorted(set(map(tuple, valid_ids)))
    if not codes:
        return {}, 0
    length = len(codes[0])
    if not length or any(len(code) != length or any(t < 0 for t in code) for code in codes):
        raise ValueError('expected nonempty codes of equal length')
    children = defaultdict(set)
    for code in codes:
        for depth in range(length):
            children[code[:depth]].add(code[depth])
    return {prefix: sorted(tokens) for prefix, tokens in children.items()}, length


def _search(step, children, length, beam_size, k, trace=None):
    if beam_size <= 0 or k <= 0 or not length:
        return []
    beam = [((), 0.0)]
    for depth in range(length):
        prefixes = [prefix for prefix, _ in beam]
        logits = step.batch(prefixes) if hasattr(step, 'batch') else [step(p) for p in prefixes]
        candidates = []
        for (prefix, score), values in zip(beam, logits):
            logp = F.log_softmax(values.double(), dim=-1)
            for token in children.get(prefix, ()):
                candidates.append((prefix + (token,), score + float(logp[token])))
        beam = sorted(candidates, key=lambda pair: (-pair[1], pair[0]))[:beam_size]
        if trace is not None:
            trace.append([{'code': list(code), 'score': score} for code, score in beam])
    return [code for code, _ in beam[:k]]


def beam_search(step: Callable[[Code], Tensor], valid_ids: list[Code],
                beam_size: int, k: int) -> list[Code]:
    children, length = _catalog_tree(valid_ids)
    return _search(step, children, length, beam_size, k)


class RQVAE(nn.Module):
    def __init__(self, feature_dim: int, latent_dim: int, levels: int, entries: int):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(feature_dim, 64), nn.ReLU(), nn.Linear(64, latent_dim))
        self.codebooks = nn.Parameter(torch.randn(levels, entries, latent_dim) * 0.02)
        self.decoder = nn.Sequential(nn.Linear(latent_dim, 64), nn.ReLU(), nn.Linear(64, feature_dim))

    def forward(self, features: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        z = self.encoder(features)
        residual, quantized, codes, losses = z, torch.zeros_like(z), [], []
        for book in self.codebooks:
            indices = (residual[:, None] - book[None]).square().sum(-1).argmin(-1)
            chosen = book[indices]
            losses.append(F.mse_loss(chosen, residual.detach()) + 0.25 * F.mse_loss(residual, chosen.detach()))
            quantized = quantized + chosen
            residual = residual - chosen.detach()
            codes.append(indices)
        straight_through = z + (quantized - z).detach()
        return self.decoder(straight_through), torch.stack(codes, 1), torch.stack(losses).mean()

    @torch.no_grad()
    def initialize_codebooks(self, features):
        residual = self.encoder(features)
        for book in self.codebooks:
            centers = residual[torch.randperm(len(residual))[:len(book)]].clone()
            if len(centers) < len(book):
                centers = residual[torch.arange(len(book)) % len(residual)].clone()
            for _ in range(25):
                labels = torch.cdist(residual, centers).argmin(1)
                for index in range(len(centers)):
                    selected = residual[labels == index]
                    if len(selected):
                        centers[index] = selected.mean(0)
            book.copy_(centers)
            residual = residual - centers[torch.cdist(residual, centers).argmin(1)]


@dataclass
class Config:
    levels: int = 3
    entries: int = 16
    latent_dim: int = 32
    tokenizer_warmup_epochs: int = 30
    tokenizer_epochs: int = 80
    tokenizer_lr: float = 0.001
    hidden: int = 64
    heads: int = 4
    encoder_layers: int = 2
    decoder_layers: int = 1
    feedforward: int = 128
    dropout: float = 0.1
    max_history: int = 50
    batch_size: int = 256
    learning_rate: float = 0.001
    weight_decay: float = 0.01
    beam_size: int = 10
    threads: int = 2


class Seq2Seq(nn.Module):
    def __init__(self, vocab_sizes, config: Config):
        super().__init__()
        self.config, self.vocab_sizes = config, list(vocab_sizes)
        offsets, start = [], 2
        for size in vocab_sizes:
            offsets.append(start)
            start += size
        self.register_buffer('offsets', torch.tensor(offsets))
        self.embedding = nn.Embedding(start, config.hidden, padding_idx=0)
        self.source_positions = nn.Embedding(config.max_history, config.hidden)
        self.target_positions = nn.Embedding(len(vocab_sizes), config.hidden)
        self.input_norm = nn.LayerNorm(config.hidden)
        self.dropout = nn.Dropout(config.dropout)
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(config.hidden, config.heads, config.feedforward,
                                       config.dropout, 'gelu', batch_first=True, norm_first=True),
            config.encoder_layers, norm=nn.LayerNorm(config.hidden), enable_nested_tensor=False)
        self.decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(config.hidden, config.heads, config.feedforward,
                                       config.dropout, 'gelu', batch_first=True, norm_first=True),
            config.decoder_layers, norm=nn.LayerNorm(config.hidden))
        self.outputs = nn.ModuleList([nn.Linear(config.hidden, size) for size in vocab_sizes])
        nn.init.normal_(self.embedding.weight, std=0.02)
        with torch.no_grad():
            self.embedding.weight[0].zero_()

    def encode(self, source):
        padding = source[:, :, 0].eq(0)
        positions = torch.arange(source.shape[1], device=source.device)
        # Pool semantic tokens within a film, keeping attention over film order.
        pooled = self.embedding(source).sum(2) / math.sqrt(source.shape[2])
        x = self.dropout(self.input_norm(pooled + self.source_positions(positions)))
        return self.encoder(x, src_key_padding_mask=padding), padding

    def decode(self, decoder_input, memory, padding):
        positions = torch.arange(decoder_input.shape[1], device=decoder_input.device)
        x = self.dropout(self.input_norm(self.embedding(decoder_input) + self.target_positions(positions)))
        causal = torch.ones((len(positions), len(positions)), dtype=torch.bool, device=x.device).triu(1)
        return self.decoder(x, memory, tgt_mask=causal, memory_key_padding_mask=padding)

    def forward(self, source, decoder_input):
        memory, padding = self.encode(source)
        hidden = self.decode(decoder_input, memory, padding)
        return [head(hidden[:, position]) for position, head in enumerate(self.outputs)]


def next_item_examples(histories: list[list[int]]) -> Iterator[tuple[list[int], int]]:
    for items in histories:
        for position in range(1, len(items)):
            yield items[:position], items[position]


class _Step:
    def __init__(self, model, memory, padding):
        self.model, self.memory, self.padding = model, memory, padding

    def batch(self, prefixes):
        depth = len(prefixes[0])
        tokens = torch.ones((len(prefixes), depth + 1), dtype=torch.long)
        if depth:
            tokens[:, 1:] = torch.tensor(prefixes) + self.model.offsets[:depth]
        hidden = self.model.decode(tokens, self.memory.expand(len(prefixes), -1, -1),
                                   self.padding.expand(len(prefixes), -1))
        return self.model.outputs[depth](hidden[:, -1])

    def __call__(self, prefix):
        return self.batch([prefix])[0]


class TIGER:
    def __init__(self, seed: int = 42, *, config: Config | None = None) -> None:
        self.seed, self.config = seed, config or Config()
        self.semantic_ids: dict[int, Code] = {}
        self.item_by_id: dict[Code, int] = {}
        self.fitted = False

    def fit(self, catalog: dict[int, list[float]], histories: list[list[int]], epochs: int = 1) -> Self:
        if epochs < 0:
            raise ValueError('epochs must be nonnegative')
        started = time.perf_counter()
        random.seed(self.seed)
        torch.manual_seed(self.seed)
        torch.set_num_threads(self.config.threads)
        torch.use_deterministic_algorithms(True)
        self.ids = sorted(catalog)
        self.index = {item: position + 1 for position, item in enumerate(self.ids)}
        if any(item not in catalog for history in histories for item in history):
            raise ValueError('history contains an item outside the supplied catalog')
        self.semantic_ids, self.item_by_id, self.training_log = {}, {}, []
        self.epochs = epochs
        if not catalog:
            self.fitted, self.fit_seconds = True, time.perf_counter() - started
            return self
        dims = {len(features) for features in catalog.values()}
        if len(dims) != 1:
            raise ValueError('catalog feature vectors must have equal lengths')
        self.feature_dim = max(next(iter(dims)), 1)
        features = torch.tensor([catalog[item] or [0.0] for item in self.ids], dtype=torch.float32)
        if not torch.isfinite(features).all():
            raise ValueError('catalog features must be finite')
        c = self.config
        self.tokenizer = RQVAE(self.feature_dim, c.latent_dim, c.levels, c.entries)
        optimizer = torch.optim.Adam(self.tokenizer.parameters(), lr=c.tokenizer_lr)
        for _ in range(c.tokenizer_warmup_epochs):
            for ix in torch.randperm(len(features)).split(c.batch_size):
                reconstruction = self.tokenizer.decoder(self.tokenizer.encoder(features[ix]))
                loss = F.mse_loss(reconstruction, features[ix])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        self.tokenizer.initialize_codebooks(features)
        for epoch in range(c.tokenizer_epochs):
            total = 0.0
            for ix in torch.randperm(len(features)).split(c.batch_size):
                reconstruction, _, qloss = self.tokenizer(features[ix])
                loss = F.mse_loss(reconstruction, features[ix]) + qloss
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.tokenizer.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                total += loss.item() * len(ix)
            if (epoch + 1) % 20 == 0:
                print(f'tokenizer epoch={epoch + 1} loss={total / len(features):.6f}', file=sys.stderr, flush=True)
        self.tokenizer.eval()
        with torch.no_grad():
            base, quantized = residual_quantize(self.tokenizer.encoder(features), self.tokenizer.codebooks)
            mse = F.mse_loss(self.tokenizer.decoder(quantized), features).item()
        self.semantic_ids = make_semantic_ids({item: tuple(row) for item, row in zip(self.ids, base.tolist())})
        self.item_by_id = {code: item for item, code in self.semantic_ids.items()}
        frequencies = Counter(map(tuple, base.tolist()))
        collisions = sum(n for n in frequencies.values() if n > 1)
        self.tokenizer_stats = dict(levels=c.levels, entries_per_level=c.entries,
                                    used_per_level=[int(len(column.unique())) for column in base.T],
                                    collision_items=collisions, collision_fraction=collisions / len(features),
                                    reconstruction_mse=mse, base_code_groups=len(frequencies))
        self._build_lookup()
        self.model = Seq2Seq(self.vocab_sizes, c)
        self._build_code_tensor()
        rows, targets = [], []
        for history in histories:
            seq = [self.index[item] for item in history]
            for position in range(1, len(seq)):
                prefix = seq[max(0, position - c.max_history):position]
                rows.append([0] * (c.max_history - len(prefix)) + prefix)
                targets.append(seq[position])
        self.training_pairs = len(rows)
        if rows:
            source_indices, target_indices = torch.tensor(rows), torch.tensor(targets)
            del rows, targets
            target_codes = self.code_tensor[target_indices] - self.model.offsets
            with torch.no_grad():
                for position, head in enumerate(self.model.outputs):
                    counts = torch.bincount(target_codes[:, position], minlength=head.out_features).float() + 1
                    head.bias.copy_((counts / counts.sum()).log())
            optimizer = torch.optim.AdamW(self.model.parameters(), lr=c.learning_rate, weight_decay=c.weight_decay)
            self.tokenizer_seconds = time.perf_counter() - started
            for epoch in range(epochs):
                self.model.train()
                total, seen, epoch_started = 0.0, 0, time.perf_counter()
                for ix in torch.randperm(len(source_indices)).split(c.batch_size):
                    source, labels = self.code_tensor[source_indices[ix]], target_codes[ix]
                    decoder_input = torch.ones_like(labels)
                    decoder_input[:, 1:] = labels[:, :-1] + self.model.offsets[:-1]
                    logits = self.model(source, decoder_input)
                    loss = sum(F.cross_entropy(values, labels[:, p]) for p, values in enumerate(logits))
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.model.parameters(), 1.0, error_if_nonfinite=True)
                    optimizer.step()
                    total += loss.item() * len(ix)
                    seen += len(ix)
                record = dict(epoch=epoch + 1, loss=total / seen, pairs=seen, seconds=time.perf_counter() - epoch_started)
                self.training_log.append(record)
                print(f'transformer {record}', file=sys.stderr, flush=True)
        else:
            self.tokenizer_seconds = time.perf_counter() - started
        self.model.eval()
        self.fitted, self.fit_seconds = True, time.perf_counter() - started
        return self

    def _build_lookup(self):
        self.children, self.code_length = _catalog_tree(list(self.item_by_id))
        self.vocab_sizes = [max(code[p] for code in self.item_by_id) + 1 for p in range(self.code_length)]
        self.vocab_sizes[:self.config.levels] = [self.config.entries] * self.config.levels

    def _build_code_tensor(self):
        self.code_tensor = torch.zeros((len(self.ids) + 1, self.code_length), dtype=torch.long)
        self.code_tensor[1:] = torch.tensor([self.semantic_ids[item] for item in self.ids]) + self.model.offsets

    def _source(self, history):
        if any(item not in self.index for item in history):
            raise ValueError('history contains an unknown catalog item')
        items = [self.index[item] for item in history[-self.config.max_history:]]
        source = self.code_tensor[torch.tensor([[0] * (self.config.max_history - len(items)) + items])].clone()
        if not items:
            source[0, -1] = 1
        return source

    @torch.inference_mode()
    def recommend(self, history: list[int], k: int) -> list[int]:
        return self.recommend_with_trace(history, k, capture_trace=False)[0]

    @torch.inference_mode()
    def recommend_with_trace(self, history, k=10, *, capture_trace=True):
        if k < 0:
            raise ValueError('k must be nonnegative')
        if not self.fitted:
            raise RuntimeError('fit must be called before recommend')
        count = min(k, len(self.ids))
        if not count:
            return [], []
        self.model.eval()
        memory, padding = self.model.encode(self._source(history))
        step = _Step(self.model, memory, padding)
        width = min(len(self.ids), max(self.config.beam_size, count))
        while True:
            trace = [] if capture_trace else None
            codes = _search(step, self.children, self.code_length, width, count, trace)
            if len(codes) >= count or width >= len(self.ids):
                return [self.item_by_id[code] for code in codes], trace or []
            width = min(len(self.ids), max(width + 1, 2 * width))

    def state(self):
        if not self.fitted or not self.ids:
            raise ValueError('saving requires a fitted nonempty catalog')
        return dict(version=1, config=asdict(self.config), seed=self.seed, ids=self.ids,
                    feature_dim=self.feature_dim, semantic_ids=self.semantic_ids,
                    tokenizer=self.tokenizer.state_dict(), model=self.model.state_dict(),
                    tokenizer_stats=self.tokenizer_stats, training_log=self.training_log,
                    training_pairs=self.training_pairs, epochs=self.epochs,
                    fit_seconds=self.fit_seconds, tokenizer_seconds=self.tokenizer_seconds)

    @classmethod
    def from_state(cls, state):
        if state['version'] != 1:
            raise ValueError('unsupported checkpoint version')
        result = cls(state['seed'], config=Config(**state['config']))
        torch.set_num_threads(result.config.threads)
        for key in ('ids', 'feature_dim', 'semantic_ids', 'tokenizer_stats', 'training_log',
                    'training_pairs', 'epochs', 'fit_seconds', 'tokenizer_seconds'):
            setattr(result, key, state[key])
        result.index = {item: position + 1 for position, item in enumerate(result.ids)}
        result.item_by_id = {code: item for item, code in result.semantic_ids.items()}
        result._build_lookup()
        c = result.config
        result.tokenizer = RQVAE(result.feature_dim, c.latent_dim, c.levels, c.entries)
        result.tokenizer.load_state_dict(state['tokenizer'], strict=True)
        result.tokenizer.eval()
        result.model = Seq2Seq(result.vocab_sizes, c)
        result.model.load_state_dict(state['model'], strict=True)
        result.model.eval()
        result._build_code_tensor()
        result.fitted = True
        return result

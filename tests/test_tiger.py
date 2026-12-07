import itertools
import math

import pytest
import torch

from submission import Config, RQVAE, TIGER, beam_search, make_semantic_ids, next_item_examples, residual_quantize


def test_residuals_and_distance_ties():
    x = torch.tensor([[1.0], [3.0]])
    books = torch.tensor([[[0.0], [2.0]], [[0.0], [1.0]]])
    codes, q = residual_quantize(x, books)
    assert codes.dtype == torch.long
    assert codes.tolist() == [[0, 1], [1, 1]]
    assert q.tolist() == [[1.0], [3.0]]
    empty, total = residual_quantize(torch.empty(0, 1), books)
    assert empty.shape == (0, 2) and total.shape == (0, 1)


def test_collision_numbers_are_numeric_and_invertible():
    result = make_semantic_ids({91: (4, 2), 3: (4, 2), 20: (7, 0), 11: (4, 2)})
    assert result == {3: (4, 2, 0), 11: (4, 2, 1), 91: (4, 2, 2), 20: (7, 0, 0)}
    assert len(set(result.values())) == len(result)


def test_full_vocab_normalization_and_lexicographic_ties():
    logits = {(): [0., 0.], (0,): [0., 8.], (1,): [0., 0.]}
    assert beam_search(lambda p: torch.tensor(logits[p]), [(0, 0), (1, 0)], 2, 2) == [(1, 0), (0, 0)]
    codes = list(itertools.product(range(3), repeat=3))
    assert beam_search(lambda p: torch.zeros(3), codes[::-1], 7, 20) == codes[:7]
    assert beam_search(lambda p: torch.zeros(3), [], 5, 5) == []


def test_unpruned_search_matches_exhaustive_joint_probabilities():
    codes = [(0, 0, 1), (0, 1, 2), (1, 0, 0), (2, 2, 0), (2, 1, 1)]
    def step(prefix):
        return torch.tensor([math.sin(1 + sum(prefix) + i * (len(prefix) + 1)) for i in range(3)])
    def score(code):
        return sum(float(torch.log_softmax(step(code[:i]).double(), 0)[token]) for i, token in enumerate(code))
    expected = sorted(codes, key=lambda code: (-score(code), code))
    assert beam_search(step, codes, 100, 100) == expected


def test_only_nonempty_training_prefixes():
    assert list(next_item_examples([[], [2], [9, 2, 11]])) == [([9], 2), ([9, 2], 11)]


def test_straight_through_updates_all_tokenizer_parts():
    torch.manual_seed(3)
    model = RQVAE(3, 5, 2, 4)
    x = torch.rand(7, 3)
    reconstruction, codes, loss = model(x)
    (torch.nn.functional.mse_loss(reconstruction, x) + loss).backward()
    assert codes.shape == (7, 2)
    for component in (model.encoder, model.decoder):
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in component.parameters())
    assert model.codebooks.grad is not None and model.codebooks.grad.abs().sum() > 0


@pytest.fixture(scope='module')
def tiny():
    c = Config(levels=2, entries=4, hidden=16, heads=2, encoder_layers=1, decoder_layers=1,
               feedforward=32, max_history=4, batch_size=8, tokenizer_warmup_epochs=2,
               tokenizer_epochs=3, dropout=0.0, threads=1, beam_size=1)
    catalog = {91: [0., 0.], 2: [1., 0.], 11: [0., 1.], 5: [1., 1.]}
    histories = [[2, 11, 5, 91], [], [91, 2], [5]]
    return TIGER(seed=13, config=c).fit(catalog, histories, epochs=2)


def test_real_fit_arbitrary_catalog_empty_history_and_widening(tiny):
    assert tiny.training_pairs == 4
    assert all(row['pairs'] == 4 for row in tiny.training_log)
    assert tiny.training_log[-1]['loss'] < tiny.training_log[0]['loss']
    for history in ([], [2], [2, 91] * 6):
        for k in (0, 1, 3, 10):
            recs = tiny.recommend(history, k)
            assert len(recs) == min(k, 4) and len(set(recs)) == len(recs)
            assert set(recs) <= {2, 5, 11, 91}
    assert sorted(tiny.recommend([2, 5, 11, 91], 10)) == [2, 5, 11, 91]
    with pytest.raises(ValueError):
        tiny.recommend([], -1)


def test_checkpoint_roundtrip_and_beam_trace(tiny, tmp_path):
    path = tmp_path / 'tiger.pt'
    torch.save(tiny.state(), path)
    restored = TIGER.from_state(torch.load(path, weights_only=True))
    assert restored.recommend([2, 11], 4) == tiny.recommend([2, 11], 4)
    ranking, trace = restored.recommend_with_trace([], 4)
    assert len(trace) == 3
    assert ranking == [restored.item_by_id[tuple(row['code'])] for row in trace[-1]][:4]


def test_empty_catalog_and_refit(tiny):
    model = TIGER().fit({}, [[]])
    assert model.recommend([], 10) == []
    restored = TIGER.from_state(tiny.state())
    restored.fit({7: [0.0]}, [[7]], epochs=0)
    assert restored.recommend([], 10) == [7]


def test_decoder_does_not_read_future_target_tokens(tiny):
    model = tiny.model.eval()
    memory, padding = model.encode(tiny._source([2, 11]))
    a = torch.tensor([[1, 2, 6]])
    b = torch.tensor([[1, 2, 7]])
    with torch.inference_mode():
        hidden_a = model.decode(a, memory, padding)
        hidden_b = model.decode(b, memory, padding)
    assert torch.allclose(hidden_a[:, :2], hidden_b[:, :2], atol=1e-6)
    assert not torch.allclose(hidden_a[:, 2], hidden_b[:, 2])


def test_complete_ranking_and_numeric_ties_with_identical_features(tiny):
    from dataclasses import replace
    config = replace(tiny.config, tokenizer_warmup_epochs=0, tokenizer_epochs=0)
    ids = list(range(2, 77, 3))
    model = TIGER(seed=2, config=config).fit({item: [0.0] for item in ids[::-1]}, [], epochs=0)
    with torch.no_grad():
        for parameter in model.model.parameters():
            parameter.zero_()
    assert model.recommend([], 13) == ids[:13]
    assert model.recommend(ids, 100) == ids


def test_fit_uses_supplied_data_without_checkpoint_loading(tiny, monkeypatch, tmp_path):
    from dataclasses import replace
    monkeypatch.chdir(tmp_path)
    def forbidden(*args, **kwargs):
        raise AssertionError('fit must not load a checkpoint')
    monkeypatch.setattr(torch, 'load', forbidden)
    config = replace(tiny.config, tokenizer_warmup_epochs=0, tokenizer_epochs=1)
    model = TIGER(seed=8, config=config).fit({300: [1.0], 102: [0.0]}, [[300, 102, 300]], epochs=1)
    assert model.training_pairs == 2
    assert sorted(model.recommend([], 10)) == [102, 300]

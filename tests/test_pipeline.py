import copy

import numpy as np
import pandas as pd
import pytest
import torch

import train
from models.ensemble_model import ELModel
from models.gan import balance_with_gan
from models.switch_transformer import SwitchMoELayer
from utils.dataset import IPFlowDataset, group_by_pair, select_flows
from utils.preprocess import campaign_groups, clean, make_splits

CPU = torch.device('cpu')


def make_table(pairs=60, seed=0):
    """`pairs` conversations of 1 to 30 flows; one in three is an attack whose `signal` feature is shifted."""
    random = np.random.default_rng(seed)
    rows = []
    for i in range(pairs):
        attack = i % 3 == 0
        for _ in range(random.integers(1, 31)):
            forward = random.random() < 0.5
            ends = (f'10.0.0.{i}', f'8.8.8.{i}')
            rows.append({'SrcIP': ends[not forward], 'DstIP': ends[forward], 'DstPort': 443, 'signal': random.normal(3 * attack),
                         'noise': random.normal(), 'constant': 1.0, 'Label': 'APT' if attack else 'BENIGN'})
    return pd.DataFrame(rows)


def test_both_directions_are_one_pair():
    pairs, rows = group_by_pair(['a', 'b', 'c'], ['b', 'a', 'a'])
    assert pairs == [('a', 'b'), ('a', 'c')]
    assert [r.tolist() for r in rows] == [[0, 1], [2]]


def test_flow_selection_is_even_and_bounded():
    assert select_flows(3, 5).tolist() == [0, 1, 2]
    chosen = select_flows(1000, 100)
    assert len(set(chosen)) == 100 and chosen[0] == 0 and chosen[-1] == 999


def test_flow_labels_cannot_influence_which_flows_are_kept():
    """Moving the APT flows of a pair somewhere else (same pair label) must give exactly the same sequences."""
    table = make_table()
    table['Label'] = 'BENIGN'
    pair = table[['SrcIP', 'DstIP']].apply(lambda r: tuple(sorted(r)), axis=1)
    attacked = pair.isin(pair.unique()[::3])
    first, last = table.copy(), table.copy()
    first.loc[attacked & ~pair.duplicated(keep='first'), 'Label'] = 'APT'
    last.loc[attacked & ~pair.duplicated(keep='last'), 'Label'] = 'APT'
    a, b = make_splits(first, 5, 1)[0], make_splits(last, 5, 1)[0]
    for name in ('train', 'valid', 'test'):
        assert torch.equal(getattr(a, name).sequences, getattr(b, name).sequences)


def test_no_pair_is_in_two_splits_and_constants_are_dropped():
    table = make_table()
    table['pair_id'] = table.groupby(table[['SrcIP', 'DstIP']].apply(lambda r: tuple(sorted(r)), axis=1)).ngroup().astype(float)
    splits = make_splits(table, 30, 1)[0]
    assert 'constant' not in splits.feature_names and 'DstPort' not in splits.feature_names
    column = splits.feature_names.index('pair_id')
    ids = [set(part.sequences[:, 0, column].tolist()) for part in (splits.train, splits.valid, splits.test)]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
    assert sum(map(len, ids)) == 60


def test_misread_packets_and_other_protocols_are_removed():
    table = make_table().assign(Protocol=6)
    arp = table.head(3).assign(SrcIP='8.6.0.1', DstIP='8.0.6.4', Protocol=0)
    ipv6 = table.head(3).assign(SrcIP='134.221.96.0', DstIP='0.0.0.32', Protocol=0)
    udp = table.head(3).assign(DstIP='8.8.8.8', Protocol=17)
    everything = pd.concat([table, arp, ipv6, udp])
    assert len(clean(everything)) == len(table) + 3
    assert len(clean(everything, tcp_only=True)) == len(table)


def test_campaign_groups():
    pairs = [('m1', 'c2'), ('m2', 'c2'), ('m2', 'c3'), ('m4', 'c4'), ('m1', 'web'), ('m9', 'web'), ('m9', 'news'), ('m9', 'mail')]
    groups = campaign_groups(pairs, [1, 1, 1, 1, 0, 0, 0, 0]).tolist()
    assert groups[0] == groups[1] == groups[2] == groups[4]  # linked by a server, then by a machine; benign traffic follows its machine
    assert groups[5] == groups[6] == groups[7]
    assert len({groups[0], groups[3], groups[5]}) == 3


def test_folds_never_share_a_campaign_and_test_every_pair_once():
    """9 machines with 5 to 6 pairs each; the feature `machine` identifies the machine."""
    table = make_table(54)
    machine = table['SrcIP'].str.split('.').str[-1].astype(int) % 9
    local = table['SrcIP'].str.startswith('10.')
    name = '10.0.0.' + machine.astype(str)
    table['SrcIP'], table['DstIP'] = table['SrcIP'].where(~local, name), table['DstIP'].where(local, name)
    table['machine'] = machine.astype(float)
    folds = make_splits(table, 30, folds=3)
    column = folds[0].feature_names.index('machine')
    for fold in folds:
        # the scaler maps equal values to equal values, so machines can be compared inside a fold
        seen, tested = (set(part.sequences[:, 0, column].tolist()) for part in (fold.train, fold.test))
        assert not seen & tested
    assert sum(len(fold.test) for fold in folds) == 54


def test_scaler_is_fitted_on_training_pairs_only():
    splits = make_splits(make_table(), 30, 1)[0]
    flows = torch.cat([s[:n] for s, n in zip(splits.train.sequences, splits.train.lengths)])
    assert torch.allclose(flows.mean(0), torch.zeros(flows.size(1)), atol=1e-4)


def test_too_few_attacks_is_a_clear_error():
    with pytest.raises(ValueError, match='min_apt_flows'):
        make_splits(make_table(), 30, min_apt_flows=1000)


@pytest.mark.parametrize('attacks', [2, 33])  # 33 = one full batch of 32 plus a batch of 1, which used to crash BatchNorm
def test_gan_balances_the_classes_and_pads_like_real_data(attacks):
    lengths = [int(n) for n in np.random.default_rng(0).integers(1, 6, 80)]
    labels = [1] * attacks + [0] * (80 - attacks)
    data = IPFlowDataset([np.random.default_rng(i).normal(size=(n, 3)) for i, n in enumerate(lengths)], labels, 8)
    added = balance_with_gan(data, CPU, epochs=2)
    assert added == 80 - 2 * attacks and (data.labels == 1).sum() == (data.labels == 0).sum()
    assert data.lengths.max() <= 5
    for sequence, length in zip(data.sequences[80:], data.lengths[80:]):
        assert sequence[length:].abs().sum() == 0 and sequence[:length].abs().sum() > 0


def test_model_shape_and_auxiliary_loss():
    model = ELModel(4)
    assert model(torch.randn(3, 12, 4), torch.tensor([12, 1, 5])).view(-1).shape == (3,)
    assert torch.as_tensor(model.aux_loss).isfinite()


def test_experts_ignore_padding():
    torch.manual_seed(0)
    layer = SwitchMoELayer(4, 8).eval()
    x = torch.randn(1, 3, 4)
    padded = torch.cat([x, torch.randn(1, 50, 4)], dim=1)
    padding = torch.arange(53).unsqueeze(0) >= 3
    expected, expected_loss = layer(x)
    output, loss = layer(padded, padding)
    assert torch.allclose(output[:, :3], expected) and output[:, 3:].abs().sum() == 0
    assert torch.isclose(loss, expected_loss)


def test_padding_does_not_change_the_prediction():
    model = ELModel(4).eval()
    x = torch.randn(1, 5, 4)
    longer = torch.cat([x, torch.zeros(1, 20, 4)], dim=1)
    assert torch.allclose(model(x, torch.tensor([5])), model(longer, torch.tensor([5])), atol=1e-5)


def test_training_returns_the_weights_of_the_best_epoch(monkeypatch):
    """Validation F1 goes 0.2, 0.9, 0.1, 0.1: the weights after epoch 2 must come back, not the last ones."""
    model = torch.nn.Linear(1, 1)
    seen, f1 = [], iter([0.2, 0.9, 0.1, 0.1])

    def fake_epoch(model, *_):
        with torch.no_grad():
            model.weight += 1
        seen.append(copy.deepcopy(model.state_dict()))
        return dict.fromkeys(('loss', 'f1'), 0.0)

    monkeypatch.setattr(train, 'train_epoch', fake_epoch)
    monkeypatch.setattr(train, 'evaluate', lambda *_: {'f1': next(f1), 'average_precision': 0.0})
    data = IPFlowDataset([np.ones((1, 1))] * 2, [0, 1], 1)
    best, history = train.train_model(model, data, data, CPU, epochs=10, patience=2)
    assert len(history) == 4
    assert torch.equal(best.weight, seen[1]['weight'])


def test_it_learns_an_easy_problem():
    torch.manual_seed(0)
    splits = make_splits(make_table(90), 10, 1)[0]
    model, _ = train.train_model(ELModel(len(splits.feature_names)), splits.train, splits.valid, CPU, epochs=6, lr=1e-3)
    assert train.evaluate(model, splits.test, CPU)['average_precision'] > 0.8

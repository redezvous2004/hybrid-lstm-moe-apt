import numpy as np
import pandas as pd
import pytest
import torch

import campaigns
import collect
import cross_dataset
from models.connection_transformer import Bins, ConnectionTransformer
from utils.behaviour import MAX_CONNECTIONS, WINDOW, behaviour, describe_pairs, first_hour, sequence


def connections(pair, times, up=200, down=500, port=443):
    n = len(times)
    return pd.DataFrame({'pair': pair, 'ts': np.array(times, float), 'server_port': port, 'duration': 1.0, 'up_pkts': 4, 'down_pkts': 5 if down else 0,
                         'up_bytes': np.broadcast_to(up, n), 'down_bytes': np.broadcast_to(down, n)})


def test_length_of_the_recording_does_not_matter():
    """The same machine recorded for one hour or for one week must give the same description."""
    short = connections('a', range(0, WINDOW, 300))
    long = connections('a', range(0, 7 * 24 * WINDOW, 300))
    a, b = (describe_pairs(first_hour(c)) for c in (short, long.iloc[::-1]))
    regular = first_hour(long)
    assert regular.ts.max() == WINDOW
    assert abs(a[0].loc['a', 'connections'] - b[0].loc['a', 'connections']) < 0.1
    assert a[0].loc['a', 'wait_median'] == b[0].loc['a', 'wait_median']


def test_pairs_without_exchange_are_dropped():
    both = pd.concat([connections('answers', [0, 10]), connections('silent', [0, 10], down=0)])
    assert first_hour(both).pair.unique().tolist() == ['answers']


def test_regular_and_irregular_visits_differ():
    regular = behaviour(connections('a', range(0, 3000, 100)))
    irregular = behaviour(connections('b', np.cumsum([1, 5, 400, 3, 900, 20, 60, 1200])))
    assert regular['wait_spread'] == 0 < irregular['wait_spread']
    assert regular['up_same'] == 1.0


@pytest.mark.parametrize('count', [1, 2, MAX_CONNECTIONS, 500])
def test_sequences_are_bounded_padded_and_finite(count):
    c = connections('a', range(count))
    values, length = sequence(c)
    assert values.shape == (MAX_CONNECTIONS, 8) and length == min(count, MAX_CONNECTIONS)
    assert (values[length:] == 0).all() and np.isfinite(values).all()
    assert np.isfinite(list(behaviour(c).values())).all()


def test_vendor_and_popular_names():
    assert collect.VENDORS.search('update.microsoft.com') and collect.VENDORS.search('microsoft.com')
    assert not collect.VENDORS.search('microsoft.com.evil.ru') and not collect.VENDORS.search('notmicrosoft.com')
    assert collect.is_popular('www.google.com', {'google.com'}) and not collect.is_popular('google.com.evil.ru', {'google.com'})


def test_captures_that_share_a_server_or_a_name_are_one_campaign(tmp_path):
    names = {'CTU-Malware-Capture-Botnet-1-1': 'Emotet', 'CTU-Malware-Capture-Botnet-2-1': 'Trojan.Emotet', 'CTU-Malware-Capture-Botnet-3-1': 'Dridex',
             'CTU-Malware-Capture-Botnet-4-1': 'Unknown', 'CTU-Malware-Capture-Botnet-5-1': 'Unknown'}
    for capture, name in names.items():
        (tmp_path / capture).mkdir()
        (tmp_path / capture / 'README.md').write_text(f'# Description\n- Probable Name: {name}\n')
    pairs = pd.DataFrame({'capture': list(names), 'server': ['1.1.1.1', '2.2.2.2', '3.3.3.3', '3.3.3.3', '5.5.5.5'], 'kind': 'malicious'})
    a, b, c, d, e = collect.campaign_of(pairs, tmp_path)
    assert a == b and c == d and len({a, c, e}) == 3


def test_a_campaign_is_tested_only_if_all_its_captures_are_listed():
    pairs = pd.DataFrame({'capture': ['x', 'y', 'z'], 'campaign': ['one', 'one', 'two']})
    assert collect.is_test(pairs, {'x', 'z'}).tolist() == [False, False, True]


def test_dataset_is_split_by_campaign():
    data = campaigns.load()
    sets = [set(data['campaign'][data['split'] == name]) for name in ('train', 'test', 'users')]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
    assert set(data['kind'][data['split'] == 'users']) == {'user'}
    rows = np.flatnonzero(data['split'] != 'users')
    for division in campaigns.divisions(data, rows):
        assert sorted(np.concatenate([score for _, score in division])) == rows.tolist()
        for train, score in division:
            assert not set(data['campaign'][train]) & set(data['campaign'][score])


def test_transformer_uses_both_inputs_and_ignores_padding():
    torch.manual_seed(0)
    model = ConnectionTransformer(8, features=5, feature_bins=4).eval()
    x, features = torch.randn(1, 6, 8), torch.randn(1, 5, 4)
    base = model(x, torch.tensor([6]), features)[0]
    padded = torch.cat([x, torch.randn(1, 10, 8)], dim=1)
    assert base.shape == (1, 16)
    assert torch.allclose(model(padded, torch.tensor([6]), features)[0], base, atol=1e-5)
    assert not torch.allclose(model(x + 1, torch.tensor([6]), features)[0], base)
    assert not torch.allclose(model(x, torch.tensor([6]), features + 1)[0], base)


def test_bins_fill_up_to_the_value():
    bins = Bins(np.arange(101.0)[:, None], 4)  # edges 0, 25, 50, 75, 100
    assert bins(np.array([[60.0]]))[0, 0].tolist() == pytest.approx([1, 1, 0.4, 0])
    assert np.isfinite(bins(np.array([[-1e9], [1e9]]))).all()
    constant = Bins(np.zeros((10, 1)), 4)  # a column that never changes must not divide by zero
    assert np.isfinite(constant(np.array([[0.0], [5.0]]))).all()


def test_scored_pairs_do_not_influence_training():
    data = campaigns.load()
    train, score = campaigns.divisions(data, np.flatnonzero(data['split'] == 'train'))[0][0]
    train, score = train[::20], score[:50]
    changed = {**data, 'labels': data['labels'].copy(), 'features': data['features'].copy(), 'sequences': data['sequences'].copy()}
    changed['labels'][score[25:]] ^= 1
    changed['features'][score[25:]] += 100
    changed['sequences'][score[25:]] += 5
    a, b = (campaigns.train_connection_transformer(d, train, score[:25], epochs=1) for d in (data, changed))
    assert np.array_equal(a, b)


@pytest.mark.parametrize('name', ['random_forest', 'boosting', 'connection_transformer'])  # TabICL would download 106 MB
def test_every_model_learns_an_easy_problem(name):
    random = np.random.default_rng(0)
    labels = np.tile([0, 1], 90)
    data = {'labels': labels, 'kind': np.where(labels == 1, 'malicious', np.where(np.arange(180) % 4 == 0, 'background', 'benign')),
            'campaign': np.array([f'{label}-{i % 12}' for i, label in enumerate(labels)]), 'lengths': np.full(180, 5),
            'features': random.normal(size=(180, 3)) + labels[:, None] * 3, 'feature_names': np.array(['connections', 'a', 'b']),
            'sequences': np.abs(random.normal(size=(180, 5, 8)) + labels[:, None, None] * 2).astype(np.float32)}  # like the real ones, never negative
    train, score = np.arange(120), np.arange(120, 180)
    if name == 'connection_transformer':  # small batches, otherwise 120 examples give only 25 training steps
        p = campaigns.train_connection_transformer(data, train, score, batch_size=16)
    else:
        p = campaigns.train_and_score(name, data, train, score)
    assert ((p > 0.5) == labels[score]).mean() > 0.85


def test_cicflowmeter_rows_become_connections_seen_from_the_machine():
    row = {'Protocol': 6, 'Timestamp': '01/01/1970 10:00:00 AM', 'FlowDuration': 2_000_000, 'TotFwdPkts': 3, 'TotBwdPkts': 4, 'TotLenFwdPkts': 10,
           'TotLenBwdPkts': 90, 'Label': 'APT', 'SrcIP': '10.0.0.5', 'DstIP': '5.5.5.5', 'SrcPort': 50000, 'DstPort': 443}
    answer = {**row, 'Timestamp': '01/01/1970 10:00:03 AM', 'SrcIP': '5.5.5.5', 'DstIP': '10.0.0.5', 'SrcPort': 443, 'DstPort': 50000}
    later = {**row, 'Timestamp': '01/01/1970 11:00:00 AM'}
    udp = {**row, 'Protocol': 17}
    c = cross_dataset.read_connections(pd.DataFrame([row, answer, later, udp]))
    assert c.pair.unique().tolist() == ['10.0.0.5|5.5.5.5'] and len(c) == 2  # the answer is a piece of the first connection
    assert c.iloc[0][['server_port', 'up_bytes', 'down_bytes', 'duration']].tolist() == [443, 100, 100, 5]

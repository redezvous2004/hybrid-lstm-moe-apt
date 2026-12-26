"""Compare the detector with gradient boosting and a random forest on the campaigns of dataset/campaigns.npz (not included, see the README).

    python campaigns.py validate   # 5-fold cross-validation by campaign inside the training set, 3 divisions: used to design the detector
    python campaigns.py test       # train on the training set, score the 30 test campaigns and the everyday computers
    python campaigns.py compare    # all 93 campaigns together, 5 folds by campaign, 3 divisions; the everyday computers are scored
                                   # by models trained on all of them

The detector is the mean of two transformers: the Connection Transformer, trained here, reads the connections of the hour one by one;
TabICL, pretrained on synthetic tables and not trained here, reads the 45 features of the hour.
"""
import argparse
import copy
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from joblib import Parallel, delayed
from joblib.externals.loky import get_reusable_executor
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import average_precision_score, f1_score, precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from models.connection_transformer import Bins, ConnectionTransformer

DATASET = Path(__file__).parent / 'dataset' / 'campaigns.npz'
SEEDS = {'random_forest': 5, 'boosting': 5, 'connection_transformer': 5, 'tabicl': 1}  # probabilities averaged over the seeds
DETECTOR = 'detector'
NAMES = [*SEEDS, DETECTOR]
BACKGROUND_WEIGHT = 4  # normal traffic of infected machines is rare but says most about what is malicious: repeat it in training


def load(path=DATASET):
    """Arrays, one row per pair: features (45 per pair), feature_names, sequences (60 connections x 8 numbers, zero padded), lengths,
    kind (benign, background, malicious or user), split (train, test or users), capture, campaign, server."""
    with np.load(path) as file:
        data = {name: file[name] for name in file.files}
    data['sequences'] = data['sequences'].astype(np.float32)
    data['lengths'] = data['lengths'].astype(np.int64)
    data['labels'] = (data['kind'] == 'malicious').astype(int)
    return data


def connection_columns(sequences, lengths):
    """What is easier to read if it is computed once: time since the first connection, ratios, and changes from one connection to the next."""
    up, down, up_pkts, down_pkts, _, gap = (sequences[..., i] for i in range(6))
    order = np.broadcast_to(np.arange(sequences.shape[1]), up.shape)
    x = np.stack([*np.moveaxis(sequences, -1, 0), np.log1p(np.cumsum(np.expm1(gap), axis=1)), up - up_pkts, down - down_pkts, up - down,
                  up == 0, down == 0, np.log1p(order)], axis=-1)
    x = np.concatenate([x, np.abs(np.diff(x[..., :5], axis=1, prepend=x[:, :1, :5]))], axis=-1)
    return x[order < lengths[:, None]].astype(np.float32)  # real connections only, one after the other


def train_connection_transformer(data, train, score, seed=0, epochs=25, batch_size=128, rate=2e-3, bins=24, device=None):
    """Fit on all of `train` for a fixed number of epochs; return the malicious probability of the pairs `score`.

    Three things keep the network from learning the campaigns by heart: half of the connections are hidden, the network must guess the behaviour
    of the hour from the visible ones, and examples are blended two by two.
    """
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')  # same code on a CPU or a GPU; the numbers differ slightly
    torch.manual_seed(seed)
    random = np.random.default_rng(seed)
    labels, lengths, raw = data['labels'], data['lengths'], data['features']

    # Bins and scaling are learned from the training pairs only
    connections = connection_columns(data['sequences'], lengths)
    owner = np.repeat(np.arange(len(lengths)), lengths)
    known = connections[np.isin(owner, train)]
    scaled = np.clip((connections - known.mean(0)) / (known.std(0) + 1e-6), -5, 5)
    connections = np.concatenate([scaled, Bins(known, bins)(connections).reshape(len(scaled), -1)], axis=1).astype(np.float32)
    connections = torch.tensor(np.concatenate([connections, np.zeros_like(connections[:1])])).to(device)  # the last row is the padding
    index = np.full(data['sequences'].shape[:2], len(owner))
    index[np.arange(index.shape[1]) < lengths[:, None]] = np.arange(len(owner))
    index, size = torch.tensor(index).to(device), torch.tensor(lengths).to(device)
    features = torch.tensor(Bins(raw[train], bins)(raw)).to(device)
    behaviour = torch.tensor(np.clip((raw - raw[train].mean(0)) / (raw[train].std(0) + 1e-6), -5, 5), dtype=torch.float32).to(device)

    weight = np.where(data['kind'] == 'background', float(BACKGROUND_WEIGHT), 1.0)
    for label in (0, 1):  # both classes count as much
        rows = train[labels[train] == label]
        weight[rows] *= len(train) / 2 / weight[rows].sum()
    weight, targets = torch.tensor(weight, dtype=torch.float32).to(device), (torch.tensor(labels, dtype=torch.float32)[:, None] * 0.9 + 0.05).to(device)

    model = ConnectionTransformer(connections.shape[1], raw.shape[1], bins).to(device)
    average = copy.deepcopy(model).eval()  # moving average of the weights, more stable than the last ones

    def inputs(rows):
        return connections[index[rows, :int(size[rows].max())]], size[rows], features[rows]

    groups = [{'params': [p for p in model.parameters() if p.ndim > 1], 'weight_decay': 1e-2},
              {'params': [p for p in model.parameters() if p.ndim <= 1], 'weight_decay': 0.0}]
    optimizer = torch.optim.AdamW(groups, lr=rate)
    steps, step = epochs * int(np.ceil(len(train) / batch_size)), 0
    for _ in range(epochs):
        batches = []
        for part in np.array_split(random.permutation(train), max(1, len(train) // (8 * batch_size))):
            part = part[np.argsort(lengths[part] + random.random(len(part)))]  # similar lengths together: less padding
            batches += [part[i:i + batch_size] for i in range(0, len(part), batch_size)]
        for i in random.permutation(len(batches)):
            rows, step = torch.tensor(batches[i], device=device), step + 1
            for group in optimizer.param_groups:
                group['lr'] = rate * min(1, step / (0.1 * steps)) * (0.5 + 0.5 * np.cos(np.pi * min(1, step / steps)))
            share, order = float(random.beta(0.2, 0.2)), torch.randperm(len(rows), device=device)
            logits, guess = model(*inputs(rows), mix=(share, order))
            target = share * targets[rows] + (1 - share) * targets[rows][order]
            loss = F.binary_cross_entropy_with_logits(logits, target.expand_as(logits), reduction='none').mean(1)
            optimizer.zero_grad()
            ((loss * weight[rows]).mean() + 0.3 * F.smooth_l1_loss(guess, behaviour[rows])).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            with torch.no_grad():
                for a, b in zip(average.parameters(), model.parameters()):
                    a.lerp_(b, 1 - min(0.99, (1 + step) / (10 + step)))
    with torch.no_grad():
        return np.concatenate([torch.sigmoid(average(*inputs(rows))[0]).mean(1).cpu().numpy() for rows in torch.tensor(score, device=device).split(256)]).astype(float)


def train_tabicl(data, train, score, seed=0, threads=None):
    """TabICL (https://arxiv.org/abs/2602.11139): a transformer pretrained on millions of synthetic tables. It is not trained here: it reads the
    training pairs as its context and predicts the others in one pass, a little like a language model answering from examples in its prompt."""
    from tabicl import TabICLClassifier
    threads = threads or min(8, os.cpu_count())
    torch.set_num_threads(threads)
    background = train[data['kind'][train] == 'background']
    train = np.concatenate([train, *[background] * (BACKGROUND_WEIGHT - 1)])
    model = TabICLClassifier(checkpoint_version='tabicl-classifier-v2-20260212.ckpt', device='cuda' if torch.cuda.is_available() else 'cpu',
                             random_state=seed, n_jobs=threads,
                             batch_size=2)  # 2 of its 8 views at a time instead of 8: same result, less memory
    model.fit(data['features'][train], data['labels'][train])
    # pairs to score do not see each other, so they can go in pieces: all at once does not fit in 16 GB
    return np.concatenate([model.predict_proba(data['features'][part])[:, 1] for part in np.array_split(score, int(np.ceil(len(score) / 1500)))])


def train_and_score(name, data, train, score, seed=0):
    torch.set_num_threads(2)
    if name == 'connection_transformer':
        return train_connection_transformer(data, train, score, seed)
    if name == 'tabicl':
        return train_tabicl(data, train, score, seed)
    background = train[data['kind'][train] == 'background']
    train = np.concatenate([train, *[background] * (BACKGROUND_WEIGHT - 1)])
    model = {'random_forest': RandomForestClassifier(300, class_weight='balanced', min_samples_leaf=2, random_state=seed),
             'boosting': HistGradientBoostingClassifier(class_weight='balanced', max_iter=200, learning_rate=0.05, min_samples_leaf=20,
                                                        l2_regularization=1, max_features=0.3, random_state=seed)}[name]
    return model.fit(data['features'][train], data['labels'][train]).predict_proba(data['features'][score])[:, 1]


def score_all(data, splits, jobs):
    """Every model on every (train, score) split; returns {(name, split): probabilities}. TabICL runs last and alone: it needs the memory."""
    tasks = [(name, seed, i) for name in SEEDS if name != 'tabicl' for seed in range(SEEDS[name]) for i in range(len(splits))]
    found = dict(zip(tasks, Parallel(jobs)(delayed(train_and_score)(name, data, *splits[i], seed) for name, seed, i in tasks)))
    get_reusable_executor().shutdown(wait=True)  # the idle workers still hold memory
    found.update({('tabicl', 0, i): train_tabicl(data, *split) for i, split in enumerate(splits)})
    out = {(name, i): np.mean([found[name, seed, i] for seed in range(SEEDS[name])], axis=0) for name in SEEDS for i in range(len(splits))}
    for i in range(len(splits)):
        out[DETECTOR, i] = (out['connection_transformer', i] + out['tabicl', i]) / 2
    return out


def report(data, rows, p):
    """`p`: probabilities of the pairs `rows`. False alarms are given per source, because an average would hide the difficult one."""
    labels, kind = data['labels'][rows], data['kind'][rows]
    same_machines = kind != 'benign'
    found = pd.Series(p[labels == 1] > 0.5).groupby(data['capture'][rows][labels == 1]).any()
    return {'precision': precision_score(labels, p > 0.5), 'recall': (p[labels == 1] > 0.5).mean(), 'f1': f1_score(labels, p > 0.5),
            'average_precision': average_precision_score(labels, p), 'false_alarms_normal_machines': (p[kind == 'benign'] > 0.5).mean(),
            'false_alarms_background': (p[kind == 'background'] > 0.5).mean(),
            'auc_same_machines': roc_auc_score(labels[same_machines], p[same_machines]), 'infected_captures_found': found.mean()}


def interval(data, rows, a, b=None, draws=1000):
    """95 % interval of the F1 of `a` (or of its advantage over `b`), drawing whole campaigns: pairs of one campaign are not independent."""
    labels, campaign = data['labels'][rows], data['campaign'][rows]
    groups = [np.flatnonzero(campaign == name) for name in np.unique(campaign)]
    kinds = [[g for g in groups if labels[g].any()], [g for g in groups if not labels[g].any()]]
    random, values = np.random.default_rng(0), []
    for _ in range(draws):
        i = np.concatenate([g[j] for g in kinds for j in random.integers(len(g), size=len(g))])
        value = f1_score(labels[i], a[i] > 0.5)
        values.append(value if b is None else value - f1_score(labels[i], b[i] > 0.5))
    return [round(float(v), 3) for v in np.quantile(values, [0.025, 0.975])]


def divisions(data, rows, repeats=3):
    """5 folds by campaign, a campaign is never on both sides; 3 different divisions, because one division moves F1 by about a point."""
    return [[(rows[a], rows[b]) for a, b in StratifiedGroupKFold(5, shuffle=True, random_state=repeat).split(rows, data['labels'][rows], data['campaign'][rows])]
            for repeat in range(repeats)]


def cross_validate(data, rows, jobs, extra=()):
    """Out-of-fold probabilities of `rows` for each division; `extra` splits are scored at the same time."""
    parts = divisions(data, rows)
    splits = [split for division in parts for split in division] + list(extra)
    found = score_all(data, splits, jobs)
    runs = []
    for d, division in enumerate(parts):
        run = {}
        for name in NAMES:
            p = np.zeros(len(data['labels']))
            for f, (_, score) in enumerate(division):
                p[score] = found[name, d * 5 + f]
            run[name] = p[rows]
        runs.append(run)
    return runs, {name: [found[name, len(splits) - len(extra) + i] for i in range(len(extra))] for name in NAMES}


def summarise(data, rows, runs):
    summary = {}
    mean = {name: np.mean([run[name] for run in runs], axis=0) for name in NAMES}
    for name in NAMES:
        table = pd.DataFrame([report(data, rows, run[name]) for run in runs])
        summary[name] = {**table.mean(), 'f1_by_division': table.f1.round(4).tolist()}
        if name != 'boosting':
            summary[name]['f1_advantage_over_boosting'] = interval(data, rows, mean[name], mean['boosting'])
    return summary


def validate(data, jobs):
    rows = np.flatnonzero(data['split'] == 'train')
    return summarise(data, rows, cross_validate(data, rows, jobs)[0])


def compare(data, jobs):
    """The test set is a random draw of 30 campaigns: too few to tell apart two models 1 point of F1 apart. Here the training and test campaigns
    are put together (93 malware campaigns, three times as many) and every model, its settings fixed beforehand, is scored out of fold."""
    rows, users = np.flatnonzero(np.isin(data['split'], ['train', 'test'])), np.flatnonzero(data['split'] == 'users')
    runs, extra = cross_validate(data, rows, jobs, extra=[(rows, users)])
    summary = summarise(data, rows, runs)
    for name in NAMES:
        summary[name]['false_alarms_everyday_computers'] = (extra[name][0] > 0.5).mean()
    summary['sizes'] = {'pairs': len(rows), 'malware_campaigns': len(np.unique(data['campaign'][rows][data['labels'][rows] == 1]))}
    return summary


def test(data, jobs):
    train, rows, users = (np.flatnonzero(data['split'] == name) for name in ('train', 'test', 'users'))
    found = score_all(data, [(train, np.concatenate([rows, users]))], jobs)
    summary = {}
    for name in NAMES:
        p = found[name, 0]
        summary[name] = {**report(data, rows, p[:len(rows)]), 'false_alarms_everyday_computers': (p[len(rows):] > 0.5).mean()}
        if name != 'boosting':
            summary[name]['f1_advantage_over_boosting'] = interval(data, rows, p[:len(rows)], found['boosting', 0][:len(rows)])
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('step', choices=['validate', 'test', 'compare'])
    parser.add_argument('--jobs', type=int, default=4, help='models trained at the same time, 2 threads each')
    parser.add_argument('--data', type=Path, default=DATASET)
    parser.add_argument('--out', type=Path, default=Path('results'))
    args = parser.parse_args()
    summary = {'validate': validate, 'test': test, 'compare': compare}[args.step](load(args.data), args.jobs)
    args.out.mkdir(parents=True, exist_ok=True)
    rounded = {str(name): {k: round(float(v), 4) if np.isscalar(v) else v for k, v in values.items()} for name, values in summary.items()}
    (args.out / f'{args.step}.json').write_text(json.dumps(rounded, indent=2) + '\n', encoding='utf-8')
    table = pd.DataFrame(rounded).T
    print(table[[c for c in table if not isinstance(table[c].dropna().iloc[0], (list, dict))]].astype(float).round(3).to_string())
    for name, values in rounded.items():
        print(name, {k: v for k, v in values.items() if isinstance(v, (list, dict))})


if __name__ == '__main__':
    main()

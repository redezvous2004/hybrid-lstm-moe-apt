"""Compare detectors on the campaigns of dataset/campaigns.npz (built by collect.py).

    python campaigns.py validate     # 5-fold cross-validation by campaign inside the training set, 3 times: used to choose the model
    python campaigns.py curve        # same, with fewer malware campaigns in the training set
    python campaigns.py test         # train on the training set, score the test campaigns and the real users
    python campaigns.py users        # same, but the training set also has the traffic of the other real users
    python campaigns.py seeds        # 5 seeds of LA-LST 2 and of boosting, averaged; one candidate chosen by validation, then tested
    python campaigns.py foundation   # same, with TabICL, a transformer pretrained on synthetic tables
    python campaigns.py pooled       # the models above, fixed, cross-validated on all 93 campaigns: training and test sets together
"""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from joblib import Parallel, delayed
from joblib.externals.loky import get_reusable_executor
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from models.ensemble_model import ELModel
from models.connection_transformer import Bins, ConnectionTransformer

DATASET = Path(__file__).parent / 'dataset' / 'campaigns.npz'
MODELS = ['connections_only', 'random_forest', 'boosting', 'la_lst', 'la_lst_2']
FINAL = 'la_lst_2'
BACKGROUND_WEIGHT = 4  # normal traffic of infected machines is rare but says most about what is malicious: repeat it in training


def load(path=DATASET):
    with np.load(path) as file:
        data = {name: file[name] for name in file.files}
    data['sequences'] = data['sequences'].astype(np.float32)
    data['lengths'] = data['lengths'].astype(np.int64)
    data['labels'] = (data['kind'] == 'malicious').astype(int)
    return data


def train_la_lst(data, train, score, seed=0, epochs=25, patience=5):
    """Fit on `train`, with one sixth of its campaigns to choose the epoch; return the malicious probability of the pairs `score`."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    labels, sequences, lengths = (data[k] for k in ('labels', 'sequences', 'lengths'))
    splitter = StratifiedGroupKFold(6, shuffle=True, random_state=seed)
    fit, valid = next(splitter.split(train, labels[train], data['campaign'][train]))
    fit, valid = train[fit], train[valid]

    # Scaling is learned from the fitted pairs only; padding stays at zero
    real = np.arange(sequences.shape[1])[None] < lengths[:, None]
    flows = sequences[fit][real[fit]]
    sequences = torch.tensor((sequences - flows.mean(0)) / (flows.std(0) + 1e-6) * real[..., None], dtype=torch.float32)
    lengths, targets = torch.tensor(lengths), torch.tensor(labels, dtype=torch.float32)
    model = ELModel(sequences.shape[2], 64)

    def forward(rows):
        return model(sequences[rows], lengths[rows]).view(-1)

    @torch.no_grad()
    def predict(rows):
        model.eval()
        return np.concatenate([torch.sigmoid(forward(batch)).numpy() for batch in torch.tensor(rows).split(256)])

    weight = (labels[fit] == 0).sum() / (labels[fit] == 1).sum()
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weight, dtype=torch.float32))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    best, best_state, waited = -1.0, None, 0
    for _ in range(epochs):
        model.train()
        for rows in torch.tensor(np.random.permutation(fit)).split(64):
            optimizer.zero_grad()
            (criterion(forward(rows), targets[rows]) + 0.01 * model.aux_loss).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        value = average_precision_score(labels[valid], predict(valid))
        if value > best:
            best, best_state, waited = value, copy.deepcopy(model.state_dict()), 0
        else:
            waited += 1
            if waited == patience:
                break
    model.load_state_dict(best_state)
    return predict(score)


def connection_columns(sequences, lengths):
    """What is easier to read if it is computed once: time since the first connection, ratios, and changes from one connection to the next."""
    up, down, up_pkts, down_pkts, _, gap = (sequences[..., i] for i in range(6))
    order = np.broadcast_to(np.arange(sequences.shape[1]), up.shape)
    x = np.stack([*np.moveaxis(sequences, -1, 0), np.log1p(np.cumsum(np.expm1(gap), axis=1)), up - up_pkts, down - down_pkts, up - down,
                  up == 0, down == 0, np.log1p(order)], axis=-1)
    x = np.concatenate([x, np.abs(np.diff(x[..., :5], axis=1, prepend=x[:, :1, :5]))], axis=-1)
    return x[order < lengths[:, None]].astype(np.float32)  # real connections only, one after the other


def train_la_lst_2(data, train, score, seed=0, epochs=25, batch_size=128, rate=2e-3, bins=24, device=None):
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


def train_tabicl(data, train, score, seed=0, threads=8):
    """TabICL (https://arxiv.org/abs/2602.11139): a transformer pretrained on millions of synthetic tables. It is not trained here: it reads the
    training pairs as its context and predicts the others in one pass, a little like a language model answering from examples in its prompt."""
    from tabicl import TabICLClassifier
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
    if name == 'la_lst_2':
        return train_la_lst_2(data, train, score, seed)
    background = train[data['kind'][train] == 'background']
    train = np.concatenate([train, *[background] * (BACKGROUND_WEIGHT - 1)])
    if name == 'la_lst':
        return train_la_lst(data, train, score, seed)
    features = data['features']
    if name == 'connections_only':
        features = features[:, data['feature_names'] == 'connections']
    model = {'connections_only': LogisticRegression(class_weight='balanced'),
             'random_forest': RandomForestClassifier(300, class_weight='balanced', min_samples_leaf=2, random_state=seed),
             'boosting': HistGradientBoostingClassifier(class_weight='balanced', max_iter=200, learning_rate=0.05, min_samples_leaf=20,
                                                        l2_regularization=1, max_features=0.3, random_state=seed)}[name]
    return model.fit(features[train], data['labels'][train]).predict_proba(features[score])[:, 1]


def report(data, rows, p):
    """`p`: probabilities of the pairs `rows`. False alarms are given per source, because an average would hide the difficult one."""
    labels, kind = data['labels'][rows], data['kind'][rows]
    same_machines = kind != 'benign'
    found = pd.Series(p[labels == 1] > 0.5).groupby(data['capture'][rows][labels == 1]).any()
    return {'precision': precision_score(labels, p > 0.5), 'recall': (p[labels == 1] > 0.5).mean(), 'f1': f1_score(labels, p > 0.5),
            'average_precision': average_precision_score(labels, p), 'false_alarms_normal_machines': (p[kind == 'benign'] > 0.5).mean(),
            'false_alarms_background': (p[kind == 'background'] > 0.5).mean(),
            'auc_same_machines': roc_auc_score(labels[same_machines], p[same_machines]), 'infected_captures_found': found.mean()}


def folds(data, repeat=0):
    rows = np.flatnonzero(data['split'] == 'train')
    splitter = StratifiedGroupKFold(5, shuffle=True, random_state=repeat)
    return rows, [(rows[a], rows[b]) for a, b in splitter.split(rows, data['labels'][rows], data['campaign'][rows])]


def validate(data, jobs, repeats=3):
    """Three different ways to make the folds: the difference between two good models is smaller than the effect of one division."""
    tasks = [(name, repeat, fold) for name in MODELS for repeat in range(repeats) for fold in range(5)]
    divisions = [folds(data, repeat) for repeat in range(repeats)]
    results = Parallel(jobs)(delayed(train_and_score)(name, data, *divisions[repeat][1][fold]) for name, repeat, fold in tasks)
    predictions = {(name, repeat): np.zeros(len(data['labels'])) for name, repeat, _ in tasks}
    for (name, repeat, fold), p in zip(tasks, results):
        predictions[name, repeat][divisions[repeat][1][fold][1]] = p
    summary = {}
    for name in MODELS:
        table = pd.DataFrame([report(data, divisions[0][0], predictions[name, repeat][divisions[0][0]]) for repeat in range(repeats)])
        summary[name] = {**table.mean(), 'f1_by_division': table.f1.round(4).tolist(), 'average_precision_by_division': table.average_precision.round(4).tolist()}
    return summary


def curve(data, jobs, sizes=(3, 6, 12, 24, 48), repeats=4):
    """Boosting only, because it is fast. Benign and background traffic stay; only the number of malware campaigns changes."""
    rows, parts = folds(data)

    def task(size, repeat, fold):
        train, score = parts[fold]
        malicious = data['labels'][train] == 1
        campaigns = np.unique(data['campaign'][train][malicious])
        chosen = np.random.default_rng(100 * repeat + fold).permutation(campaigns)[:size]
        train = train[~malicious | np.isin(data['campaign'][train], chosen)]
        return train_and_score('boosting', data, train, score, repeat)

    tasks = [(size, repeat, fold) for size in sizes for repeat in range(repeats) for fold in range(len(parts))]
    results = dict(zip(tasks, Parallel(jobs)(delayed(task)(*t) for t in tasks)))
    summary = {}
    for size in sizes:
        runs = []
        for repeat in range(repeats):
            p = np.zeros(len(data['labels']))
            for fold, (_, score) in enumerate(parts):
                p[score] = results[size, repeat, fold]
            runs.append(report(data, rows, p[rows]))
        table = pd.DataFrame(runs)
        summary[size] = {**table.mean(), 'f1_std': table.f1.std(ddof=0)}
    return summary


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


def test(data, jobs, seeds=(0, 1, 2)):
    train, rows, users = (np.flatnonzero(data['split'] == name) for name in ('train', 'test', 'users'))
    score = np.concatenate([rows, users])
    tasks = [(name, seed) for name in MODELS for seed in seeds]
    results = dict(zip(tasks, Parallel(jobs)(delayed(train_and_score)(name, data, train, score, seed) for name, seed in tasks)))
    runs = [{name: results[name, seed] for name in MODELS} for seed in seeds]
    summary = {}
    for name in runs[0]:
        table = pd.DataFrame([{**report(data, rows, run[name][:len(rows)]), 'false_alarms_real_users': (run[name][len(rows):] > 0.5).mean()}
                              for run in runs])
        summary[name] = {**table.mean(), 'f1_std': table.f1.std(ddof=0), 'f1_interval': interval(data, rows, runs[0][name][:len(rows)])}
    for other in ('la_lst', 'random_forest', 'boosting'):
        summary[FINAL][f'f1_advantage_over_{other}'] = interval(data, rows, runs[0][FINAL][:len(rows)], runs[0][other][:len(rows)])
    alarms = pd.Series(runs[0][FINAL][len(rows):] > 0.5).groupby(data['capture'][users]).mean()
    summary[FINAL]['false_alarms_by_user'] = alarms.round(4).to_dict()
    return summary


def seeds(data, jobs, count=5, repeats=3):
    """Second attempt, decided before the test predictions were read: LA-LST 2 and boosting are each trained with 5 seeds and their
    probabilities averaged. Candidates: A = LA-LST 2 x5, B = mean of LA-LST 2 x5 and boosting x5. The one with the higher validation F1
    is compared once with boosting x5 on the test campaigns. All rows are reported, the chosen one is marked."""
    train, rows, people = (np.flatnonzero(data['split'] == name) for name in ('train', 'test', 'users'))
    score = np.concatenate([rows, people])
    divisions = [folds(data, repeat) for repeat in range(repeats)]
    names = ['la_lst_2', 'boosting']
    tasks = [(name, seed, None, None) for name in names for seed in range(count)]
    tasks += [(name, seed, repeat, fold) for name in names for seed in range(count) for repeat in range(repeats) for fold in range(5)]

    def task(name, seed, repeat, fold):
        return train_and_score(name, data, train, score, seed) if repeat is None else train_and_score(name, data, *divisions[repeat][1][fold], seed)

    results = dict(zip(tasks, Parallel(jobs)(delayed(task)(*t) for t in tasks)))

    def combine(get):
        a, b = (np.mean([get(name, seed) for seed in range(count)], axis=0) for name in names)
        return {'boosting_x5': b, 'A_la_lst_2_x5': a, 'B_la_lst_2_x5_and_boosting_x5': (a + b) / 2}

    validation = []
    for repeat in range(repeats):
        def out_of_fold(name, seed, repeat=repeat):
            p = np.zeros(len(data['labels']))
            for fold in range(5):
                p[divisions[repeat][1][fold][1]] = results[name, seed, repeat, fold]
            return p[divisions[0][0]]
        validation.append(combine(out_of_fold))
    summary = {}
    for name in validation[0]:
        table = pd.DataFrame([report(data, divisions[0][0], v[name]) for v in validation])
        summary[name] = {f'validation_{k}': v for k, v in table.mean().items()}
    chosen = max(['A_la_lst_2_x5', 'B_la_lst_2_x5_and_boosting_x5'], key=lambda name: summary[name]['validation_f1'])
    tested = combine(lambda name, seed: results[name, seed, None, None])
    for name, p in tested.items():
        summary[name].update({f'test_{k}': v for k, v in report(data, rows, p[:len(rows)]).items()})
        summary[name]['test_false_alarms_real_users'] = (p[len(rows):] > 0.5).mean()
        if name != 'boosting_x5':
            summary[name]['test_f1_advantage_over_boosting_x5'] = interval(data, rows, p[:len(rows)], tested['boosting_x5'][:len(rows)])
        summary[name]['chosen_before_test'] = float(name == chosen)
    return summary


def foundation(data, jobs, count=5, repeats=3):
    """Third attempt, decided before the test predictions were made. Validation: TabICL 0.876, LA-LST 2 x5 + TabICL 0.882 (F1).
    The better one, C1 = mean of LA-LST 2 x5 and TabICL, is compared once with boosting x5 on the test campaigns. TabICL runs one fold
    at a time: two at once do not fit in 16 GB."""
    train, rows, people = (np.flatnonzero(data['split'] == name) for name in ('train', 'test', 'users'))
    score = np.concatenate([rows, people])
    divisions = [folds(data, repeat) for repeat in range(repeats)]
    names = ['la_lst_2', 'boosting']
    tasks = [(name, seed, None, None) for name in names for seed in range(count)]
    tasks += [(name, seed, repeat, fold) for name in names for seed in range(count) for repeat in range(repeats) for fold in range(5)]

    def task(name, seed, repeat, fold):
        return train_and_score(name, data, train, score, seed) if repeat is None else train_and_score(name, data, *divisions[repeat][1][fold], seed)

    results = dict(zip(tasks, Parallel(jobs)(delayed(task)(*t) for t in tasks)))
    get_reusable_executor().shutdown(wait=True)  # the idle workers still hold memory that TabICL needs
    for repeat in [None, *range(repeats)]:
        for fold in [None] if repeat is None else range(5):
            pair = (train, score) if repeat is None else divisions[repeat][1][fold]
            results['tabicl', 0, repeat, fold] = train_tabicl(data, *pair, threads=12)

    def combine(get):
        a, b, t = np.mean([get('la_lst_2', s) for s in range(count)], axis=0), np.mean([get('boosting', s) for s in range(count)], axis=0), get('tabicl', 0)
        return {'boosting_x5': b, 'la_lst_2_x5': a, 'tabicl': t, 'C1_la_lst_2_x5_and_tabicl': (a + t) / 2}

    validation = []
    for repeat in range(repeats):
        def out_of_fold(name, seed, repeat=repeat):
            p = np.zeros(len(data['labels']))
            for fold in range(5):
                p[divisions[repeat][1][fold][1]] = results[name, seed, repeat, fold]
            return p[divisions[0][0]]
        validation.append(combine(out_of_fold))
    summary = {}
    for name in validation[0]:
        table = pd.DataFrame([report(data, divisions[0][0], v[name]) for v in validation])
        summary[name] = {**{f'validation_{k}': v for k, v in table.mean().items()}, 'validation_f1_by_division': table.f1.round(4).tolist()}
    tested = combine(lambda name, seed: results[name, seed, None, None])
    for name, p in tested.items():
        summary[name].update({f'test_{k}': v for k, v in report(data, rows, p[:len(rows)]).items()})
        summary[name]['test_false_alarms_real_users'] = (p[len(rows):] > 0.5).mean()
        if name != 'boosting_x5':
            summary[name]['test_f1_advantage_over_boosting_x5'] = interval(data, rows, p[:len(rows)], tested['boosting_x5'][:len(rows)])
    return summary


def pooled(data, jobs, count=5, repeats=3):
    """The test set is a random draw of 30 campaigns: too few to tell apart models 1 point of F1 apart. Here the training and test campaigns are
    put together (93 malware campaigns) and every model, with the settings fixed above, is scored out of fold, 5 folds by campaign, 3 divisions.
    Rule fixed before the run: C1 is called better than boosting only if the whole 95 % interval of its F1 advantage is above 0."""
    rows = np.flatnonzero(np.isin(data['split'], ['train', 'test']))
    divisions = []
    for repeat in range(repeats):
        splitter = StratifiedGroupKFold(5, shuffle=True, random_state=repeat)
        divisions.append([(rows[a], rows[b]) for a, b in splitter.split(rows, data['labels'][rows], data['campaign'][rows])])
    tasks = [(name, seed, repeat, fold) for name in ('la_lst_2', 'boosting') for seed in range(count) for repeat in range(repeats) for fold in range(5)]
    results = dict(zip(tasks, Parallel(jobs)(delayed(train_and_score)(name, data, *divisions[repeat][fold], seed) for name, seed, repeat, fold in tasks)))
    get_reusable_executor().shutdown(wait=True)  # the idle workers still hold memory that TabICL needs
    for repeat in range(repeats):
        for fold in range(5):
            results['tabicl', 0, repeat, fold] = train_tabicl(data, *divisions[repeat][fold], threads=12)

    def out_of_fold(name, repeat):
        seeds = range(1) if name == 'tabicl' else range(count)
        p = np.zeros(len(data['labels']))
        for fold in range(5):
            p[divisions[repeat][fold][1]] = np.mean([results[name, seed, repeat, fold] for seed in seeds], axis=0)
        return p[rows]

    models = []
    for repeat in range(repeats):
        a, b, t = (out_of_fold(name, repeat) for name in ('la_lst_2', 'boosting', 'tabicl'))
        models.append({'boosting_x5': b, 'la_lst_2_x5': a, 'tabicl': t, 'C1_la_lst_2_x5_and_tabicl': (a + t) / 2, 'B_la_lst_2_x5_and_boosting_x5': (a + b) / 2})
    summary = {}
    for name in models[0]:
        table = pd.DataFrame([report(data, rows, m[name]) for m in models])
        mean = np.mean([m[name] for m in models], axis=0)
        summary[name] = {**table.mean(), 'f1_by_division': table.f1.round(4).tolist()}
        if name != 'boosting_x5':
            summary[name]['f1_advantage_over_boosting_x5'] = interval(data, rows, mean, np.mean([m['boosting_x5'] for m in models], axis=0))
    summary['sizes'] = {'pairs': len(rows), 'malware_campaigns': len(np.unique(data['campaign'][rows][data['labels'][rows] == 1]))}
    return summary


def users(data, jobs):
    """Each real user in turn is kept out of training; the normal traffic of the others is added to the training set."""
    train, rows, people = (np.flatnonzero(data['split'] == name) for name in ('train', 'test', 'users'))
    groups = np.unique(data['campaign'][people])  # two captures of the same person are kept out together
    tasks = [(name, group) for name in MODELS for group in groups]

    def task(name, group):
        out = data['campaign'][people] == group
        return train_and_score(name, data, np.concatenate([train, people[~out]]), np.concatenate([rows, people[out]]))

    results = dict(zip(tasks, Parallel(jobs)(delayed(task)(*t) for t in tasks)))
    runs = {group: {name: results[name, group] for name in MODELS} for group in groups}
    summary = {}
    for name in MODELS:
        alarms = np.zeros(len(people))
        for group in groups:
            alarms[data['campaign'][people] == group] = runs[group][name][len(rows):] > 0.5
        table = pd.DataFrame([report(data, rows, runs[group][name][:len(rows)]) for group in groups])
        summary[name] = {**table.mean(), 'false_alarms_real_users': alarms.mean(),
                         'false_alarms_by_user': pd.Series(alarms).groupby(data['capture'][people]).mean().round(4).to_dict()}
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('step', choices=['validate', 'curve', 'test', 'users', 'seeds', 'foundation', 'pooled'])
    parser.add_argument('--jobs', type=int, default=4, help='models trained at the same time, 2 threads each')
    parser.add_argument('--out', type=Path, default=Path('results/campaigns'))
    args = parser.parse_args()
    summary = {'validate': validate, 'curve': curve, 'test': test, 'users': users, 'seeds': seeds, 'foundation': foundation, 'pooled': pooled}[args.step](load(), args.jobs)
    args.out.mkdir(parents=True, exist_ok=True)
    rounded = {str(name): {k: round(float(v), 4) if np.isscalar(v) else v for k, v in values.items()} for name, values in summary.items()}
    (args.out / f'{args.step}.json').write_text(json.dumps(rounded, indent=2) + '\n', encoding='utf-8')
    table = pd.DataFrame(rounded).T
    print(table[[c for c in table if not isinstance(table[c].dropna().iloc[0], (list, dict))]].astype(float).round(3).to_string())
    for name, values in rounded.items():
        print(name, {k: v for k, v in values.items() if isinstance(v, (list, dict))})


if __name__ == '__main__':
    main()

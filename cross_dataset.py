"""Train on dataset/campaigns.npz, test on the CICFlowMeter table used by main.py: other tool, other labels, no common campaign.

    python cross_dataset.py --data data/flowFeatures.csv
    python cross_dataset.py --data data/flowFeatures.csv --foundation   # boosting x5, LA-LST 2 x5, TabICL and LA-LST 2 x5 + TabICL
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from joblib.externals.loky import get_reusable_executor
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

from campaigns import MODELS, load, train_and_score, train_tabicl
from collect import is_local
from utils.behaviour import describe_pairs, first_hour
from utils.preprocess import MISREAD_ADDRESSES, TCP

COLUMNS = ['SrcIP', 'DstIP', 'SrcPort', 'DstPort', 'Protocol', 'Timestamp', 'FlowDuration', 'TotFwdPkts', 'TotBwdPkts', 'TotLenFwdPkts',
           'TotLenBwdPkts', 'Label']


def read_connections(table):
    """Turn CICFlowMeter rows into connections seen from the monitored machine."""
    t = table[(table.Protocol == TCP) & ~table.SrcIP.isin(MISREAD_ADDRESSES) & ~table.DstIP.isin(MISREAD_ADDRESSES)]
    local = {address: bool(is_local(address)) for address in {*t.SrcIP, *t.DstIP}}
    source, target = t.SrcIP.map(local), t.DstIP.map(local)
    forward = (source & ~(target & (t.SrcPort < t.DstPort))).to_numpy()  # between two local machines, the server has the lower port

    def pick(a, b):
        return np.where(forward, t[a], t[b])

    c = pd.DataFrame({'machine': pick('SrcIP', 'DstIP'), 'server': pick('DstIP', 'SrcIP'), 'client_port': pick('SrcPort', 'DstPort'),
                      'server_port': pick('DstPort', 'SrcPort'),
                      'ts': pd.to_datetime(t.Timestamp, dayfirst=True).astype('datetime64[s]').astype('int64').to_numpy(float),
                      'duration': t.FlowDuration.to_numpy() / 1e6, 'up_pkts': pick('TotFwdPkts', 'TotBwdPkts'), 'down_pkts': pick('TotBwdPkts', 'TotFwdPkts'),
                      'up_bytes': pick('TotLenFwdPkts', 'TotLenBwdPkts'), 'down_bytes': pick('TotLenBwdPkts', 'TotLenFwdPkts'),
                      'malicious': (t.Label == 'APT').to_numpy()})
    c['pair'] = c.machine + '|' + c.server
    return merge_pieces(c)


def merge_pieces(c, gap=60):
    """CICFlowMeter cuts one connection into several rows; join the rows with the same ports that are less than `gap` seconds apart."""
    keys = ['pair', 'client_port', 'server_port']
    c = c.sort_values([*keys, 'ts'], kind='stable')
    end = c.ts + c.duration
    same = (c[keys] == c[keys].shift()).all(axis=1) & (c.ts - end.shift() < gap)
    pieces = c.assign(end=end).groupby((~same).cumsum())
    merged = pieces.agg({'pair': 'first', 'server': 'first', 'server_port': 'first', 'malicious': 'max', 'ts': 'min', 'end': 'max', 'up_pkts': 'sum',
                         'down_pkts': 'sum', 'up_bytes': 'sum', 'down_bytes': 'sum'})
    return merged.assign(duration=merged.end - merged.ts).drop(columns='end')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--out', type=Path, default=Path('results/campaigns/cross_dataset.json'))
    parser.add_argument('--foundation', action='store_true')
    args = parser.parse_args()

    c = first_hour(read_connections(pd.read_csv(args.data, usecols=COLUMNS)))
    features, sequences, lengths = describe_pairs(c)
    labels = c.groupby('pair').malicious.max().loc[features.index].to_numpy(int)

    data = load()
    linked = set(data['campaign'][np.isin(data['server'], c.server.unique()) & (data['labels'] == 1)])
    train = np.flatnonzero((data['split'] != 'users') & ~np.isin(data['campaign'], list(linked)))
    score = len(data['labels']) + np.arange(len(labels))
    data['features'] = np.concatenate([data['features'], features[list(data['feature_names'])].to_numpy(np.float32)])
    data['sequences'], data['lengths'] = np.concatenate([data['sequences'], sequences]), np.concatenate([data['lengths'], lengths])
    metrics = {'precision': lambda p: precision_score(labels, p > 0.5), 'recall': lambda p: recall_score(labels, p > 0.5),
               'f1': lambda p: f1_score(labels, p > 0.5), 'average_precision': lambda p: average_precision_score(labels, p),
               'auc': lambda p: roc_auc_score(labels, p)}
    if args.foundation:
        tasks = [(name, seed) for name in ('la_lst_2', 'boosting') for seed in range(5)]
        found = dict(zip(tasks, Parallel(args.jobs)(delayed(train_and_score)(name, data, train, score, seed) for name, seed in tasks)))
        a, b = (np.mean([found[name, seed] for seed in range(5)], axis=0) for name in ('la_lst_2', 'boosting'))
        get_reusable_executor().shutdown(wait=True)  # the idle workers still hold memory that TabICL needs
        t = train_tabicl(data, train, score, threads=12)
        runs = [{'boosting_x5': b, 'la_lst_2_x5': a, 'tabicl': t, 'C1_la_lst_2_x5_and_tabicl': (a + t) / 2}]
    else:
        seeds = (0, 1, 2)
        tasks = [(name, seed) for name in MODELS for seed in seeds]
        found = dict(zip(tasks, Parallel(args.jobs)(delayed(train_and_score)(name, data, train, score, seed) for name, seed in tasks)))
        runs = [{name: found[name, seed] for name in MODELS} for seed in seeds]
    summary = {name: {metric: round(float(np.mean([function(run[name]) for run in runs])), 4) for metric, function in metrics.items()} for name in runs[0]}
    training = np.unique(data['campaign'][train][data['labels'][train] == 1])
    summary['sizes'] = {'pairs': len(labels), 'malicious': int(labels.sum()), 'training_campaigns': len(training)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(pd.DataFrame(summary).T.to_string())


if __name__ == '__main__':
    main()

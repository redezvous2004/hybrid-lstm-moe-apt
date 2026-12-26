"""What one pair of addresses did during the first hour after its first contact: a feature vector and a sequence of connections.

Everything is measured over one hour for every pair. Infected machines are recorded for weeks and normal ones for a few hours, so without
this limit a model learns how long the recording lasted.

A connection table has the columns pair, ts (seconds), server_port, duration, up_pkts, down_pkts, up_bytes, down_bytes, sorted by time.
"up" means from the monitored machine to the server.
"""
import numpy as np
import pandas as pd

WINDOW = 3600
MAX_CONNECTIONS = 60
WEB_PORTS = (80, 443)
log = np.log1p


def spread(values):
    """Median absolute deviation relative to the median: 0 = always the same value, as in automatic check-ins."""
    if not len(values):
        return 0.0
    median = np.median(values)
    return min(float(np.median(np.abs(values - median)) / (median + 1e-6)), 10)


def behaviour(c):
    n = len(c)
    ts, up, down, duration = (c[name].to_numpy(float) for name in ('ts', 'up_bytes', 'down_bytes', 'duration'))
    gaps = np.diff(ts)
    waits = gaps[gaps > 2]  # connections opened together, as for a web page, are one visit
    up_pkts, down_pkts = c.up_pkts.to_numpy(float), c.down_pkts.to_numpy(float)
    result = {
        'connections': log(n), 'visits': log(len(waits) + 1), 'span': log(ts[-1] - ts[0]), 'active_minutes': len(np.unique((ts - ts[0]) // 60)) / 60,
        'late': (ts - ts[0] > 1800).mean(), 'burst': (gaps <= 2).mean() if n > 1 else 0.0,
        'overlap': (ts[1:] < (ts + duration)[:-1]).mean() if n > 1 else 0.0,
        'wait_median': log(np.median(waits)) if len(waits) else -1.0, 'wait_spread': spread(waits) if len(waits) > 2 else -1.0,
        'gap_q10': log(np.quantile(gaps, 0.1)) if n > 1 else -1.0, 'gap_q90': log(np.quantile(gaps, 0.9)) if n > 1 else -1.0,
        'gap_max': log(gaps.max()) if n > 1 else -1.0,
        'unanswered': (down_pkts == 0).mean(), 'with_data': ((up > 0) & (down > 0)).mean(), 'empty': ((up == 0) & (down == 0)).mean(),
        'small': ((up < 300) & (down < 300)).mean(), 'big_down': (down > 50000).mean(),
        'up_share': (up.sum() + 1) / (up.sum() + down.sum() + 2), 'up_over_down': np.median(log(up) - log(down)),
        'packets_ratio': log(up_pkts.sum()) - log(down_pkts.sum()),
        'bytes_per_packet_up': up.sum() / max(up_pkts.sum(), 1), 'bytes_per_packet_down': down.sum() / max(down_pkts.sum(), 1),
        'web_port': float(c.server_port.mode().iloc[0] in WEB_PORTS),
    }
    for name, values in (('up', up), ('down', down), ('duration', duration)):
        result.update({f'{name}_median': log(np.median(values)), f'{name}_q10': log(np.quantile(values, 0.1)), f'{name}_q90': log(np.quantile(values, 0.9)),
                       f'{name}_max': log(values.max()), f'{name}_first': log(values[0]), f'{name}_spread': spread(values)})
        if name != 'duration':
            result.update({f'{name}_total': log(values.sum()), f'{name}_same': np.unique(values, return_counts=True)[1].max() / n})
    return result


def sequence(c):
    """At most MAX_CONNECTIONS connections, evenly spaced, 8 numbers each, padded with zeros. Returns (array, real length)."""
    columns = [log(c[name].to_numpy(float)) for name in ('up_bytes', 'down_bytes', 'up_pkts', 'down_pkts', 'duration')]
    columns += [log(np.diff(c.ts.to_numpy(float), prepend=c.ts.iloc[0])), c.server_port.isin(WEB_PORTS).to_numpy(float), (c.down_pkts > 0).to_numpy(float)]
    rows = np.stack(columns, axis=1)
    if len(rows) > MAX_CONNECTIONS:
        rows = rows[np.linspace(0, len(rows) - 1, MAX_CONNECTIONS).round().astype(int)]
    padded = np.zeros((MAX_CONNECTIONS, rows.shape[1]), dtype=np.float32)
    padded[:len(rows)] = rows
    return padded, len(rows)


def first_hour(connections):
    """Connections of the first hour of each pair, for the pairs that really exchanged data (both ways)."""
    c = connections.sort_values(['pair', 'ts'], kind='stable')
    c = c[c.ts - c.groupby('pair').ts.transform('min') <= WINDOW]
    return c[((c.up_bytes > 0) & (c.down_bytes > 0)).groupby(c.pair).transform('any')]


def describe_pairs(connections):
    """Feature table (one row per pair), sequences and lengths, in the same order."""
    names, features, sequences = [], [], []
    for pair, c in connections.groupby('pair', sort=True):
        names.append(pair)
        features.append(behaviour(c))
        sequences.append(sequence(c))
    return pd.DataFrame(features, index=names), np.stack([s for s, _ in sequences]), np.array([n for _, n in sequences])

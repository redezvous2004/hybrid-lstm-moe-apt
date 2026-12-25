"""From a CICFlowMeter table to train / validation / test sequences, one sequence per pair of IP addresses."""
from collections import Counter
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.preprocessing import StandardScaler

from utils.dataset import IPFlowDataset, group_by_pair

# Identifiers and capture details. A model that sees them can memorise hosts instead of learning behaviour.
IGNORED_COLUMNS = ['publicIP', 'FlowID', 'SrcPort', 'DstPort', 'Timestamp', 'Protocol', 'FlowDuration']

# CICFlowMeter reads some packets that are not IPv4 as if they were, and turns their header bytes into "addresses":
# ARP starts with 08 06 00 01 08 00 06 04, IPv6 with 86 dd 60 00.
MISREAD_ADDRESSES = ['8.6.0.1', '8.0.6.4', '134.221.96.0']
TCP = 6


@dataclass
class Splits:
    train: IPFlowDataset
    valid: IPFlowDataset
    test: IPFlowDataset
    feature_names: list


def clean(df: pd.DataFrame, tcp_only=False) -> pd.DataFrame:
    """Drop misread packets, the ignored columns, the rows with a missing or infinite value, and exact duplicates."""
    df = df[~(df['SrcIP'].isin(MISREAD_ADDRESSES) | df['DstIP'].isin(MISREAD_ADDRESSES))]
    if tcp_only:
        df = df[df['Protocol'] == TCP]
    df = df.drop(columns=[c for c in IGNORED_COLUMNS if c in df.columns])
    return df.replace([np.inf, -np.inf], np.nan).dropna().drop_duplicates().reset_index(drop=True)


def campaign_groups(pairs, labels):
    """One group number per pair. Pairs of the same campaign, or of the same machine, get the same number.

    Two APT pairs that share an address (infected machine or attacker's server) belong together, and so on from pair to pair. A benign pair
    follows its infected machine if it has one, otherwise its address that appears in the most pairs, which is the monitored machine.
    """
    parent = {}

    def find(address):
        parent.setdefault(address, address)
        while parent[address] != address:
            address = parent[address]
        return address

    for (a, b), label in zip(pairs, labels):
        if label:
            parent[find(a)] = find(b)
    infected = set(parent)
    frequency = Counter(address for pair in pairs for address in pair)
    keys = [find(max(pair, key=lambda address: (address in infected, frequency[address], address))) for pair in pairs]
    numbers = {key: number for number, key in enumerate(dict.fromkeys(keys))}
    return np.array([numbers[key] for key in keys])


def make_splits(df: pd.DataFrame, max_flows=100, min_apt_flows=1, seed=42, tcp_only=False, folds=0) -> list[Splits]:
    """Split by IP pair, stratified by label. A pair is never in two sets.

    folds=0: one split, 64 / 16 / 20.
    folds=k: k splits. Each campaign and each monitored machine is in the test set of exactly one of them, and absent from its training set.

    Everything that is learned from data (constant columns, means, deviations) comes from the training pairs only.
    """
    df = clean(df, tcp_only)
    pairs, rows = group_by_pair(df['SrcIP'], df['DstIP'])
    is_apt = (df['Label'] == 'APT').to_numpy()
    labels = np.array([is_apt[r].sum() >= min_apt_flows for r in rows], dtype=int)
    if min(np.bincount(labels, minlength=2)) < 5:
        raise ValueError(f'{labels.sum()} APT pairs out of {len(labels)} with min_apt_flows={min_apt_flows}: at least 5 of each class '
                         'are needed for a stratified split')

    everything = np.arange(len(pairs))
    if folds:
        splitter = StratifiedGroupKFold(folds, shuffle=True, random_state=seed)
        outer = list(splitter.split(everything, labels, campaign_groups(pairs, labels)))
    else:
        outer = [train_test_split(everything, test_size=0.20, stratify=labels, random_state=seed)]
    features = df.select_dtypes('number')
    return [_prepare(features, rows, labels, rest, test, max_flows, seed) for rest, test in outer]


def _prepare(features, rows, labels, rest, test, max_flows, seed):
    train, valid = train_test_split(rest, test_size=0.20, stratify=labels[rest], random_state=seed)
    train_rows = np.concatenate([rows[i] for i in train])
    kept = [c for c in features.columns if features[c].to_numpy()[train_rows].std() > 0]
    values = features[kept].to_numpy(dtype=np.float64)
    values = StandardScaler().fit(values[train_rows]).transform(values)

    def subset(indices):
        return IPFlowDataset([values[rows[i]] for i in indices], labels[indices], max_flows)

    return Splits(subset(train), subset(valid), subset(test), kept)

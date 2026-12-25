"""From a CICFlowMeter table to train / validation / test sequences, one sequence per pair of IP addresses."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from utils.dataset import IPFlowDataset, group_by_pair

# Identifiers and capture details. A model that sees them can memorise hosts instead of learning behaviour.
IGNORED_COLUMNS = ['publicIP', 'FlowID', 'SrcPort', 'DstPort', 'Timestamp', 'Protocol', 'FlowDuration']

# CICFlowMeter reads ARP packets as if they were IP: the header bytes 08 06 00 01 08 00 06 04 become these two "addresses".
ARP_ADDRESSES = ['8.6.0.1', '8.0.6.4']


@dataclass
class Splits:
    train: IPFlowDataset
    valid: IPFlowDataset
    test: IPFlowDataset
    feature_names: list


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Drop ARP packets, the ignored columns, the rows with a missing or infinite value, and exact duplicates."""
    df = df[~(df['SrcIP'].isin(ARP_ADDRESSES) & df['DstIP'].isin(ARP_ADDRESSES))]
    df = df.drop(columns=[c for c in IGNORED_COLUMNS if c in df.columns])
    return df.replace([np.inf, -np.inf], np.nan).dropna().drop_duplicates().reset_index(drop=True)


def make_splits(df: pd.DataFrame, max_flows=100, min_apt_flows=10, seed=42) -> Splits:
    """Split 64 / 16 / 20 by IP pair, stratified by label.

    A pair is never in two splits. Everything that is learned from data (constant columns, means, deviations) comes from the training
    pairs only.
    """
    df = clean(df)
    pairs, rows = group_by_pair(df['SrcIP'], df['DstIP'])
    is_apt = (df['Label'] == 'APT').to_numpy()
    labels = np.array([is_apt[r].sum() >= min_apt_flows for r in rows], dtype=int)
    if min(np.bincount(labels, minlength=2)) < 5:
        raise ValueError(f'{labels.sum()} APT pairs out of {len(labels)} with min_apt_flows={min_apt_flows}: at least 5 of each class '
                         'are needed for a stratified split')

    everything = np.arange(len(pairs))
    rest, test = train_test_split(everything, test_size=0.20, stratify=labels, random_state=seed)
    train, valid = train_test_split(rest, test_size=0.20, stratify=labels[rest], random_state=seed)

    features = df.select_dtypes('number')
    train_rows = np.concatenate([rows[i] for i in train])
    kept = [c for c in features.columns if features[c].to_numpy()[train_rows].std() > 0]
    values = features[kept].to_numpy(dtype=np.float64)
    values = StandardScaler().fit(values[train_rows]).transform(values)

    def subset(indices):
        return IPFlowDataset([values[rows[i]] for i in indices], labels[indices], max_flows)

    return Splits(subset(train), subset(valid), subset(test), kept)

import numpy as np
import torch
from torch.utils.data import Dataset


def group_by_pair(sources, destinations):
    """Rows of each unordered IP pair: A->B and B->A are one conversation. Pairs keep the order of the file, so runs are repeatable."""
    groups = {}
    for row, pair in enumerate(zip(sources, destinations)):
        groups.setdefault(tuple(sorted(pair)), []).append(row)
    return list(groups), [np.array(rows) for rows in groups.values()]


def select_flows(count, max_flows):
    """Which flows to keep from a pair that has more than `max_flows`: evenly spaced ones, first and last included.

    The choice must not look at the labels. The first version of this project picked APT flows first, also in the test set: in production
    nobody can tell the model which flows are malicious.
    """
    if count <= max_flows:
        return np.arange(count)
    return np.linspace(0, count - 1, max_flows).round().astype(int)


class IPFlowDataset(Dataset):
    """One item per IP pair: (max_flows x features, zero padded), label, real length."""

    def __init__(self, flows_per_pair, labels, max_flows=100):
        self.max_flows = max_flows
        self.sequences = torch.zeros(len(flows_per_pair), max_flows, flows_per_pair[0].shape[1])
        self.lengths = torch.zeros(len(flows_per_pair), dtype=torch.long)
        self.labels = torch.tensor(np.asarray(labels), dtype=torch.float32)
        for i, flows in enumerate(flows_per_pair):
            flows = flows[select_flows(len(flows), max_flows)]
            self.sequences[i, :len(flows)] = torch.from_numpy(flows).float()
            self.lengths[i] = len(flows)

    def append(self, sequences, labels, lengths):
        self.sequences = torch.cat([self.sequences, sequences])
        self.labels = torch.cat([self.labels, labels])
        self.lengths = torch.cat([self.lengths, lengths])

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return self.sequences[idx], self.labels[idx], self.lengths[idx]

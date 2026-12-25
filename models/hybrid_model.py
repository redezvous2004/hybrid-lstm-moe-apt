import torch
import torch.nn as nn

from models.ensemble_model import ELModel


class HybridModel(nn.Module):
    """The LSTM + Switch Transformer reads the connections one by one; a small branch reads the behaviour features of the whole hour."""

    def __init__(self, connection_size, feature_size, hidden_size=64):
        super().__init__()
        self.sequence = ELModel(connection_size, hidden_size)
        self.sequence.classifier = nn.Identity()
        self.features = nn.Sequential(nn.Linear(feature_size, hidden_size), nn.LayerNorm(hidden_size), nn.ReLU(), nn.Dropout(0.3))
        self.classifier = nn.Sequential(nn.Linear(2 * hidden_size, hidden_size), nn.ReLU(), nn.Dropout(0.3), nn.Linear(hidden_size, 1))

    def forward(self, sequences, lengths, features):
        output = self.classifier(torch.cat([self.sequence(sequences, lengths), self.features(features)], dim=1))
        self.aux_loss = self.sequence.aux_loss
        return output

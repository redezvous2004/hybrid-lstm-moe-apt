import copy

import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader

THRESHOLD = 0.6  # probability from which a pair is reported as APT


def scores(labels, probabilities):
    predictions = [p > THRESHOLD for p in probabilities]
    return {
        'accuracy': accuracy_score(labels, predictions),
        'precision': precision_score(labels, predictions, zero_division=0),
        'recall': recall_score(labels, predictions, zero_division=0),
        'f1': f1_score(labels, predictions, zero_division=0),
        'average_precision': average_precision_score(labels, probabilities),  # does not depend on the threshold
    }


def train_epoch(model, train_loader, criterion, optimizer, scaler, device):
    model.train()
    total_loss = 0
    labels, probabilities = [], []

    for batch_flows, batch_labels, batch_lengths in train_loader:
        batch_flows, batch_labels, batch_lengths = batch_flows.to(device), batch_labels.to(device), batch_lengths.to(device)

        optimizer.zero_grad()
        with torch.autocast(device.type, enabled=scaler.is_enabled()):
            outputs = model(batch_flows, batch_lengths).view(-1)
            # The auxiliary loss pushes the router to use all the experts
            loss = criterion(outputs, batch_labels) + 0.01 * model.aux_loss

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        probabilities += torch.sigmoid(outputs.detach()).float().tolist()
        labels += batch_labels.tolist()

    return {'loss': total_loss / len(train_loader), **scores(labels, probabilities)}


@torch.no_grad()
def predict(model, dataset, device, batch_size=64):
    """APT probability of every sequence, in the order of the dataset."""
    model.eval()
    probabilities = []
    for flows, _, lengths in DataLoader(dataset, batch_size=batch_size):
        probabilities += torch.sigmoid(model(flows.to(device), lengths.to(device)).view(-1)).tolist()
    return probabilities


def evaluate(model, dataset, device):
    return scores(dataset.labels.tolist(), predict(model, dataset, device))


def train_model(model, train_dataset, valid_dataset, device, epochs=30, patience=6, batch_size=32, lr=3e-4, pos_weight=1.0):
    """Train, keep the epoch with the best F1 on the *validation* set, and stop after `patience` epochs without progress.

    The test set is not an argument on purpose: it must play no part in choosing a model.
    """
    loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, pin_memory=device.type == 'cuda')
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == 'cuda')

    history = []
    best_key, best_state, no_improve = None, None, 0
    for epoch in range(epochs):
        train_metrics = train_epoch(model, loader, criterion, optimizer, scaler, device)
        valid_metrics = evaluate(model, valid_dataset, device)
        history.append({'train': train_metrics, 'valid': valid_metrics})
        print(f'Epoch {epoch + 1:2d}/{epochs}  loss {train_metrics["loss"]:.4f}  train F1 {train_metrics["f1"]:.4f}  '
              f'valid F1 {valid_metrics["f1"]:.4f}  valid AP {valid_metrics["average_precision"]:.4f}')

        key = (valid_metrics['f1'], valid_metrics['average_precision'])
        if best_key is None or key > best_key:
            best_key, no_improve = key, 0
            best_state = copy.deepcopy(model.state_dict())  # state_dict() alone is a view that training keeps changing
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f'Early stopping at epoch {epoch + 1}')
                break

    model.load_state_dict(best_state)
    return model, history

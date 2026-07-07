import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

def train_epoch(model, train_loader, criterion, optimizer, scaler, device):
    model.train()
    total_loss = 0
    all_preds = []
    all_labels = []

    for batch_flows, batch_labels, batch_lengths in train_loader:
        batch_flows = batch_flows.to(device)
        batch_labels = batch_labels.to(device)
        batch_lengths = batch_lengths.to(device)

        optimizer.zero_grad()

        with torch.cuda.amp.autocast():
            outputs = model(batch_flows, batch_lengths)
            outputs = outputs.view(-1)
            loss = criterion(outputs, batch_labels)

            # Add Switch Transformer load balancing auxiliary loss
            if hasattr(model, 'aux_loss'):
                loss = loss + 0.01 * model.aux_loss

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()

        preds = torch.sigmoid(outputs.detach())
        preds = (preds > 0.6).float()
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(batch_labels.cpu().numpy())

    return {
        'loss': total_loss / len(train_loader),
        'accuracy': accuracy_score(all_labels, all_preds),
        'precision': precision_score(all_labels, all_preds),
        'recall': recall_score(all_labels, all_preds),
        'f1': f1_score(all_labels, all_preds)
    }

@torch.no_grad()
def evaluate(model, test_loader, device):
    model.eval()
    all_preds = []
    all_labels = []

    for batch_flows, batch_labels, batch_lengths in test_loader:
        batch_flows = batch_flows.to(device)
        batch_lengths = batch_lengths.to(device)

        outputs = model(batch_flows, batch_lengths)
        outputs = outputs.view(-1)

        preds = torch.sigmoid(outputs)
        preds = (preds > 0.6).float()
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(batch_labels.numpy())

    return {
        'accuracy': accuracy_score(all_labels, all_preds),
        'precision': precision_score(all_labels, all_preds),
        'recall': recall_score(all_labels, all_preds),
        'f1': f1_score(all_labels, all_preds)
    }

def train_model(model, train_loader, test_loader, device, epochs=10):
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([3.0]).to(device))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.0001,
        weight_decay=0.05
    )

    scaler = torch.cuda.amp.GradScaler()

    history = {
    'train_loss': [], 'train_acc': [], 'train_prec': [], 'train_rec': [], 'train_f1': [],
    'test_acc': [], 'test_prec': [], 'test_rec': [], 'test_f1': []
    }

    best_precision = 0
    patience = 10
    no_improve = 0

    for epoch in range(epochs):
        train_metrics = train_epoch(model, train_loader, criterion, optimizer, scaler)
        test_metrics = evaluate(model, test_loader, device)

        history['train_loss'].append(train_metrics['loss'])
        history['train_acc'].append(train_metrics['accuracy'])
        history['train_prec'].append(train_metrics['precision'])
        history['train_rec'].append(train_metrics['recall'])
        history['train_f1'].append(train_metrics['f1'])
        history['test_acc'].append(test_metrics['accuracy'])
        history['test_prec'].append(test_metrics['precision'])
        history['test_rec'].append(test_metrics['recall'])
        history['test_f1'].append(test_metrics['f1'])

        if test_metrics['precision'] > best_precision:
            best_f1 = test_metrics['precision']
            best_state = model.state_dict()
            no_improve = 0
        else:
            no_improve += 1

        if no_improve >= patience:
            print(f"Early stopping at epoch {epoch+1}")
            model.load_state_dict(best_state)
            break

        print(f'Epoch {epoch+1}/{epochs}')
        print(f'Train - Loss: {train_metrics["loss"]:.4f}, Acc: {train_metrics["accuracy"]:.4f}, Prec: {train_metrics["precision"]:.4f}, Rec: {train_metrics["recall"]:.4f}, F1: {train_metrics["f1"]:.4f}')
        print(f'Test - Acc: {test_metrics["accuracy"]:.4f}, Prec: {test_metrics["precision"]:.4f}, Rec: {test_metrics["recall"]:.4f}, F1: {test_metrics["f1"]:.4f}')
    return model, history
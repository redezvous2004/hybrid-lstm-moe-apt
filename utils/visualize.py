import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import torch

def plot_confusion_matrix(model, test_loader, device):
        model.eval()
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for batch_flows, batch_labels, batch_lengths in test_loader:
                batch_flows = batch_flows.to(device)
                batch_lengths = batch_lengths.to(device)

                outputs = model(batch_flows, batch_lengths)
                outputs = outputs.view(-1)

                preds = torch.sigmoid(outputs)
                preds = (preds > 0.6).float()
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(batch_labels.numpy())

        cm = confusion_matrix(all_labels, all_preds, labels=[0, 1])

        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[0, 1])
        disp.plot(cmap=plt.cm.Blues)
        plt.title('Confusion Matrix')
        plt.show()


def plot_training_history(history):
    fig, axes = plt.subplots(1, 5, figsize=(22, 4))

    # Loss (chỉ có train)
    axes[0].plot(history['train_loss'], 'b-o', label='Train Loss')
    axes[0].set_title('Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    metrics = [
    ('acc', 'Accuracy'),
    ('prec', 'Precision'),
    ('rec', 'Recall'),
    ('f1', 'F1 Score'),
    ]

    for ax, (key, title) in zip(axes[1:], metrics):
        ax.plot(history[f'train_{key}'], 'b-o', label='Train')
        ax.plot(history[f'test_{key}'], 'r-o', label='Test')
        ax.set_title(title)
        ax.set_xlabel('Epoch')
        ax.set_ylabel(title)
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

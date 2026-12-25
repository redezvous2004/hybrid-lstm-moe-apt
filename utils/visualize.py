import matplotlib

matplotlib.use('Agg')  # write files, so the pipeline also runs on a server without a screen
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import ConfusionMatrixDisplay  # noqa: E402


def plot_confusion_matrix(labels, probabilities, threshold, path):
    display = ConfusionMatrixDisplay.from_predictions(labels, [float(p > threshold) for p in probabilities], labels=[0, 1],
                                                      display_labels=['BENIGN', 'APT'], cmap='Blues')
    display.ax_.set_title('Test set')
    display.figure_.savefig(path, dpi=120, bbox_inches='tight')
    plt.close(display.figure_)


def plot_training_history(history, path):
    fig, axes = plt.subplots(1, 5, figsize=(22, 4))
    axes[0].plot([h['train']['loss'] for h in history], 'b-o', label='Train')
    axes[0].set_title('Loss')
    for ax, key in zip(axes[1:], ['accuracy', 'precision', 'recall', 'f1']):
        ax.plot([h['train'][key] for h in history], 'b-o', label='Train')
        ax.plot([h['valid'][key] for h in history], 'r-o', label='Validation')
        ax.set_title(key.capitalize())
    for ax in axes:
        ax.set_xlabel('Epoch')
        ax.grid(True, alpha=0.3)
        ax.legend()
    fig.savefig(path, dpi=120, bbox_inches='tight')
    plt.close(fig)

"""Train and test the APT detector.

    python main.py --data data/flowFeatures.csv
    python main.py --data sample/sample_data.csv --min-apt-flows 1 --seeds 0 1 2 3 4     # small demo, a minute or two on a CPU
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from baselines import run_baselines
from models.ensemble_model import ELModel
from models.gan import balance_with_gan
from train import THRESHOLD, predict, scores, train_model
from utils.preprocess import make_splits
from utils.visualize import plot_confusion_matrix, plot_training_history


def run_once(df, args, seed, device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    splits = make_splits(df, args.max_flows, args.min_apt_flows, seed)
    for name in ('train', 'valid', 'test'):
        part = getattr(splits, name)
        print(f'{name}: {len(part)} IP pairs, {int(part.labels.sum())} APT')

    results = run_baselines(splits, seed)
    synthetic = 0 if args.no_gan else balance_with_gan(splits.train, device, args.gan_epochs)
    print(f'{synthetic} synthetic APT sequences added to the training set')

    positives = splits.train.labels.sum().item()
    model = ELModel(len(splits.feature_names)).to(device)
    model, history = train_model(model, splits.train, splits.valid, device, args.epochs,
                                 pos_weight=(len(splits.train) - positives) / positives)
    probabilities = predict(model, splits.test, device)
    results['lstm_switch_transformer'] = scores(splits.test.labels.tolist(), probabilities)
    return results, (model, history, splits, probabilities)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', type=Path, default=Path('data/flowFeatures.csv'))
    parser.add_argument('--out', type=Path, default=Path('results/latest'))
    parser.add_argument('--seeds', type=int, nargs='+', default=[42], help='one full run (split, GAN, training) per seed')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--gan-epochs', type=int, default=100)
    parser.add_argument('--no-gan', action='store_true', help='weight the loss instead of adding synthetic sequences')
    parser.add_argument('--max-flows', type=int, default=100)
    parser.add_argument('--min-apt-flows', type=int, default=10, help='APT flows a pair needs to be labelled APT')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    df = pd.read_csv(args.data)
    args.out.mkdir(parents=True, exist_ok=True)

    runs = []
    for seed in args.seeds:
        print(f'\n=== seed {seed} ===')
        results, (model, history, splits, probabilities) = run_once(df, args, seed, device)
        runs.append(results)
        if seed == args.seeds[0]:
            torch.save(model.state_dict(), args.out / 'model.pt')
            plot_training_history(history, args.out / 'history.png')
            plot_confusion_matrix(splits.test.labels.tolist(), probabilities, THRESHOLD, args.out / 'confusion_matrix.png')

    summary = {name: {metric: {'mean': round(float(np.mean([r[name][metric] for r in runs])), 4),
                               'std': round(float(np.std([r[name][metric] for r in runs])), 4)} for metric in runs[0][name]}
               for name in runs[0]}
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    (args.out / 'metrics.json').write_text(json.dumps({'settings': settings, 'test': summary}, indent=2) + '\n', encoding='utf-8')

    print(f'\nTest set, {len(runs)} run(s)')
    for name, metrics in summary.items():
        print(f'{name:26s}' + '  '.join(f'{m} {v["mean"]:.3f}±{v["std"]:.3f}' for m, v in metrics.items()))


if __name__ == '__main__':
    main()

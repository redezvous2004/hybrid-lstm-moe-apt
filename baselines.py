"""Simple models on the same splits. A deep model is only worth its cost if it beats these."""
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from train import scores


def summarise(dataset):
    """Mean and standard deviation of each feature over the real flows, plus the number of flows."""
    rows = []
    for sequence, length in zip(dataset.sequences.numpy(), dataset.lengths.tolist()):
        flows = sequence[:length]
        rows.append(np.concatenate([flows.mean(axis=0), flows.std(axis=0), [length]]))
    return np.array(rows)


def run_baselines(splits, seed=42):
    train_x, test_x = summarise(splits.train), summarise(splits.test)
    train_y, test_y = splits.train.labels.numpy(), splits.test.labels.numpy()
    models = {
        'always_apt': (DummyClassifier(strategy='constant', constant=1), slice(None)),
        'number_of_flows_only': (LogisticRegression(class_weight='balanced'), slice(-1, None)),
        'one_threshold': (DecisionTreeClassifier(max_depth=1, class_weight='balanced', random_state=seed), slice(None)),
        'logistic_regression': (LogisticRegression(class_weight='balanced', max_iter=2000), slice(None)),
        'random_forest': (RandomForestClassifier(300, class_weight='balanced', random_state=seed), slice(None)),
    }
    return {name: scores(test_y, model.fit(train_x[:, columns], train_y).predict_proba(test_x[:, columns])[:, 1])
            for name, (model, columns) in models.items()}

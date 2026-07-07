import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupShuffleSplit

def preprocessing(df: pd.DataFrame):
    df = df[df['FlowPkts/s'] != np.inf]
    for col in df.columns:
        if len(df[col].unique()) == 1:
            df.drop(col, axis=1, inplace=True)
    df = df.drop_duplicates()

    # Create sorted ip pairs
    ip_pairs = [tuple(sorted([src_ip, dst_ip])) for src_ip, dst_ip in zip(df['SrcIP'], df['DstIP'])]
    numerical_columns = [col for col in df.columns if col not in ['Label', 'SrcIP', 'DstIP'] and df[col].dtype in ['int64', 'float64']]

    # Create data
    X = df[numerical_columns]
    y = df['Label']

    # Group-based split: all flows from an IP pair go to the same set
    pair_labels = [f"{p[0]}_{p[1]}" for p in ip_pairs]
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(gss.split(X, y, groups=pair_labels))

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]
    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]
    pairs_train = [ip_pairs[i] for i in train_idx]
    pairs_test = [ip_pairs[i] for i in test_idx]

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test, pairs_train, pairs_test
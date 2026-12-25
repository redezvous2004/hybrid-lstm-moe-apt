# LA-LST: LSTM + Switch Transformer for APT detection

Detects **Advanced Persistent Threat (APT)** traffic. Network flows are grouped by pair of IP addresses, and a neural network (LSTM followed
by a Switch Transformer with a mixture of experts) classifies the sequence of flows of each pair as `APT` or `BENIGN`.

```
flows (CICFlowMeter) → one sequence per IP pair → GAN adds APT sequences if they are the minority → LSTM → Switch Transformer → APT?
```

## Results

**Short version:** F1 is 0.97 when the test traffic resembles the training traffic, and **0.84 on attack campaigns the model has never seen**. In that second,
more realistic case its F1 is no better than that of counting the flows between two addresses.

### Full dataset

1,671,393 flows, 1,884 IP pairs. Three tests:

1. **All flows.** Random split by IP pair, after removing misread packets: 1,817 pairs, 242 APT.
2. **TCP only.** Practically all attack flows use TCP, while most benign flows do not, so a model could score well just by recognising the protocol. This test
   compares TCP with TCP: 1,175 pairs, 241 APT.
3. **TCP only, new campaigns.** Same pairs, but attack campaigns and monitored machines of the test set are absent from training. 3 folds: every
   pair is tested once, by a model that never saw its campaign.

Mean ± standard deviation of 5 runs. In test 3 the folds are the same in every run, so ± only measures the randomness of training:

| F1 | 1. All flows | 2. TCP only | 3. TCP only, new campaigns |
|---|---|---|---|
| Always answer APT | 0.233 ± 0.000 | 0.339 ± 0.000 | 0.340 ± 0.000 |
| Number of flows only | 0.691 ± 0.028 | 0.829 ± 0.031 | 0.840 ± 0.003 |
| One threshold on one feature | 0.732 ± 0.070 | 0.858 ± 0.040 | 0.691 ± 0.001 |
| Logistic regression | 0.946 ± 0.021 | 0.940 ± 0.023 | 0.759 ± 0.029 |
| Random forest | 0.953 ± 0.020 | 0.952 ± 0.014 | 0.819 ± 0.022 |
| **LSTM + Switch Transformer** | 0.966 ± 0.022 | 0.974 ± 0.023 | 0.843 ± 0.029 |

| Test 3 in detail | Precision | Recall | F1 | Average precision |
|---|---|---|---|---|
| Number of flows only | 0.812 ± 0.001 | 0.869 ± 0.005 | 0.840 ± 0.003 | 0.772 ± 0.001 |
| Random forest | 0.957 ± 0.009 | 0.717 ± 0.031 | 0.819 ± 0.022 | 0.949 ± 0.008 |
| **LSTM + Switch Transformer** | 0.943 ± 0.005 | 0.763 ± 0.049 | 0.843 ± 0.029 | 0.898 ± 0.030 |
| LSTM + Switch Transformer, no GAN | 0.942 ± 0.022 | 0.790 ± 0.021 | 0.859 ± 0.018 | 0.936 ± 0.013 |

What this shows:

- **The model does not rely on the protocol**: its score does not drop from test 1 to test 2.
- **Random splits overestimate it.** The neural network goes from 0.97 to 0.84 on new campaigns; its recall
  is 0.76, so about one malicious pair in four is missed.
- **Counting flows is a strong baseline.** Infected machines contact their server again and again: half of the APT pairs have more than 3,000 flows,
  against 6 for benign ones (the baseline counts up to 100, like the network). Part of this is real behaviour, part may be how long each capture lasted.
- **The neural network does not clearly beat a random forest** on new campaigns: slightly better F1, lower average precision.
- **The GAN brings no measurable gain.** Without it, F1 is 0.962 in test 2 (with: 0.974) and 0.859 in test 3 (with: 0.843), all within the variation between runs.

The first version of this project, still in the [notebook](notebook_file/LA_LST.ipynb), reported an F1 of 0.979. That number was optimistic: flows were chosen using their labels, also
in the test set, and the test score was displayed after every epoch.

### Sample dataset

The full dataset is too large for this repository. The 1,000 flows of `sample/` only check that the pipeline works (5 runs):

| Sample | F1 | Average precision |
|---|---|---|
| Always answer APT | 0.850 ± 0.000 | 0.739 ± 0.000 |
| Number of flows only | 0.000 ± 0.000 | 0.696 ± 0.028 |
| One threshold on one feature | 0.882 ± 0.021 | 0.924 ± 0.029 |
| Logistic regression | 0.965 ± 0.011 | 0.951 ± 0.044 |
| Random forest | 0.967 ± 0.015 | 0.996 ± 0.004 |
| **LSTM + Switch Transformer** | 0.941 ± 0.038 | 0.992 ± 0.007 |

## Usage

```bash
pip install -r requirements.txt

# the sample, about 2 minutes on a CPU
python main.py --data sample/sample_data.csv --max-flows 30 --seeds 0 1 2 3 4 --out results/sample

# the three tests on the full dataset, 10 to 20 minutes each on a CPU
python main.py --data data/flowFeatures.csv --seeds 0 1 2 3 4 --out results/all_flows
python main.py --data data/flowFeatures.csv --seeds 0 1 2 3 4 --out results/tcp --tcp-only
python main.py --data data/flowFeatures.csv --seeds 0 1 2 3 4 --out results/tcp_new_campaigns --tcp-only --folds 3

python -m pytest
```

`python main.py --help` lists the options. Each run writes `metrics.json`, the training curves, the confusion matrix and the weights.

## Method

1. **Features.** [CICFlowMeter](https://github.com/ahlashkari/CICFlowMeter) computes statistics of each flow: packet sizes, times between packets, flags… Addresses, ports
   and timestamps are not given to the model, so it cannot memorise hosts.
   Misread packets are removed: CICFlowMeter reads ARP and IPv6 headers as if they were IPv4, which creates addresses such as `8.6.0.1` or
   `134.221.96.0`. They were almost half of the benign flows.
2. **Sequences.** A→B and B→A belong to the same pair. A pair with more than 100 flows is reduced to 100 evenly spaced ones, without looking at the
   labels. A pair is `APT` if it has an APT flow; no pair of the dataset mixes both labels.
3. **Split.** 64 % training, 16 % validation, 20 % test, by pair: a pair is never in two sets. With `--folds 3`, the test set is made of
   campaigns and machines absent from training. Two attacks belong to the same campaign if they share an infected machine or a server. Scaling is learned from the training pairs only.
4. **Augmentation.** If APT pairs are the minority, a GAN trained on the APT training sequences generates more. Synthetic sequences copy the length
   distribution of real ones; otherwise the classifier could recognise them by their length.
5. **Model.** A linear layer, an LSTM, then a transformer layer whose feed-forward part is 4 experts with top-1 routing
   ([Switch Transformers](https://arxiv.org/abs/2101.03961)). A balancing loss keeps all the experts in use. The output is averaged over the real flows.
6. **Selection.** The epoch with the best validation F1 is kept. The test set is used once, at the end.

| Path | Content |
|---|---|
| `main.py` | Command line: split, augment, train, test, report |
| `train.py` | Training loop, early stopping, metrics |
| `baselines.py` | From "always APT" to a random forest, on the same splits |
| `models/` | Classifier, mixture of experts, GAN |
| `utils/` | Cleaning, splitting, sequences, plots |
| `tests/` | Among others: labels cannot influence the input, no pair in two sets, best epoch restored |

## Data

[Stratosphere Laboratory malware captures](https://www.stratosphereips.org/datasets-malware), converted with CICFlowMeter. To use your own capture, produce a CSV with the columns of
`sample/sample_data.csv`; `Label` is `APT` or `BENIGN`.

## Limits

- Few independent examples: the 241 APT pairs form 14 groups of linked attacks, one of which has 131 pairs, and 94 % of the benign TCP pairs come
  from 3 machines. Test 3 is therefore a rough estimate, and more campaigns would be needed for a precise one.
- The epoch is chosen on validation pairs that come from the training campaigns, also in test 3.
- The probability threshold (0.6) was chosen by hand. Average precision is reported because it does not depend on it.

For research purposes. Check the licences of the datasets and of CICFlowMeter before any commercial use.

# LA-LST: LSTM + Switch Transformer for APT detection

Detects **Advanced Persistent Threat (APT)** traffic. Network flows are grouped by pair of IP addresses, and a neural network (LSTM followed
by a Switch Transformer with a mixture of experts) classifies the sequence of flows of each pair as `APT` or `BENIGN`.

```
flows (CICFlowMeter) → one sequence per IP pair → GAN adds APT sequences if they are the minority → LSTM → Switch Transformer → APT?
```

## Results

### Full dataset

1,295,864 flows, 1,884 IP pairs, last epoch of the run saved in the [notebook](notebook_file/LA_LST.ipynb):

| Test pairs | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| 377 (46 APT) | 0.995 | 0.958 | 1.000 | 0.979 |

**Read these numbers as optimistic.** They come from the first version of the pipeline, which had two problems that are now fixed:

- When a pair had too many flows, the flows labelled APT were kept first, *also in the test set*. A real detector does not know those labels.
- There was no validation set: the test score was displayed after every epoch.

The full dataset is too large for this repository and the corrected pipeline has not been run on it yet, so there is no corrected number.

### Sample dataset

What can be reproduced from this repository: the 1,000 flows of `sample/`, 5 runs with different splits (49 test pairs each), mean ± standard deviation.

| Model | Precision | Recall | F1 | Average precision |
|---|---|---|---|---|
| Always answer APT | 0.694 ± 0.000 | 1.000 ± 0.000 | 0.819 ± 0.000 | 0.694 ± 0.000 |
| Number of flows only | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.628 ± 0.034 |
| One threshold on one feature | 0.975 ± 0.031 | 0.865 ± 0.040 | 0.916 ± 0.022 | 0.936 ± 0.025 |
| Logistic regression | 0.949 ± 0.032 | 0.965 ± 0.022 | 0.956 ± 0.024 | 0.935 ± 0.053 |
| Random forest | 0.971 ± 0.026 | 0.977 ± 0.022 | 0.974 ± 0.019 | 0.995 ± 0.008 |
| **LSTM + Switch Transformer** | 0.941 ± 0.031 | 0.935 ± 0.022 | 0.938 ± 0.025 | 0.983 ± 0.016 |

This is a check that the pipeline works, not evidence about real traffic: the sample is tiny, and a pair counts as APT from 1 APT flow instead
of 10. APT is the majority here, so the GAN is not used. What the table shows:

- **The sample is easy.** One threshold on one feature already reaches an F1 of 0.92. The two classes may differ by how the traffic was captured, not only by
  how attackers behave.
- **The neural network does not beat a random forest.** It has to do so on the full dataset to justify its cost.

## Usage

```bash
pip install -r requirements.txt

# the sample, about 2 minutes on a CPU
python main.py --data sample/sample_data.csv --min-apt-flows 1 --max-flows 30 --seeds 0 1 2 3 4 --out results/sample

# the full dataset
python main.py --data data/flowFeatures.csv --out results/full

python -m pytest
```

`python main.py --help` lists the options. Each run writes `metrics.json`, the training curves, the confusion matrix and the weights.

## Method

1. **Features.** [CICFlowMeter](https://github.com/ahlashkari/CICFlowMeter) computes statistics of each flow: packet sizes, times between packets, flags… Addresses, ports
   and timestamps are not given to the model, so it cannot memorise hosts.
   ARP packets are removed: CICFlowMeter reads their header as the IP addresses `8.6.0.1` and `8.0.6.4`, which made up 138 of the 475 benign
   flows of the sample.
2. **Sequences.** A→B and B→A belong to the same pair. A pair with more than 100 flows is reduced to 100 evenly spaced ones, without looking at the
   labels. A pair is `APT` if it has at least 10 APT flows.
3. **Split.** 64 % training, 16 % validation, 20 % test, by pair: a pair is never in two sets. Scaling is learned from the training pairs only.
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

- Different pairs can still share a host or an attack campaign, so the test measures new *pairs*, not new *campaigns*. Holding out a whole
  campaign would be the next, harder test.
- The probability threshold (0.6) was chosen by hand. Average precision is reported because it does not depend on it.

For research purposes. Check the licences of the datasets and of CICFlowMeter before any commercial use.

# LA-LST: detecting malware traffic with an LSTM and a Switch Transformer

Finds the traffic that malware sends to its servers, from connection logs only: how often two machines talk, how much and at what rhythm, never the content.

The project has two parts:

| | Part 1: many campaigns | Part 2: original experiment |
|---|---|---|
| Data | 229 public captures, 93 malware campaigns, included in `dataset/` | 1 dataset, 14 groups of linked attacks, not included |
| One example | what a machine and a server did during **one hour** | up to 100 flows between two addresses |
| Model | hybrid network + gradient boosting | LSTM + Switch Transformer, GAN |
| Code | `collect.py`, `campaigns.py`, `cross_dataset.py` | `main.py` |

A *campaign* is a set of captures of the same malware, or that contact the same malicious server.

## Results

**Short version.** On 30 malware campaigns never seen in training, F1 is **0.91** (0.87 with the original network). But on computers in everyday use, the same model
raises a false alarm for **40 %** of the servers they contact, against 3 % on the laboratory's clean machines. Training on other everyday computers lowers this to
**17 %**. That is still far too many for real use: this is a study, not a product.

### Part 1: many campaigns

**Why.** In part 2 counting flows was as good as the neural network. One reason: infected machines had been recorded for weeks (median 386 hours per pair) and normal
ones for minutes (0.1 hour), so the *length of the recording* gave the answer away. Here every pair is observed for exactly one hour, and counting connections alone falls to an F1 of 0.28.

**Choosing the model.** 5-fold cross-validation on the training campaigns; a campaign is never on both sides:

| Validation | F1 | Average precision | False alarms, clean machines | False alarms, infected machines |
|---|---|---|---|---|
| Number of connections only | 0.465 | 0.462 | 41.9 % | 15.2 % |
| Random forest | 0.824 | 0.928 | 4.8 % | 18.6 % |
| Gradient boosting | 0.849 | 0.936 | 3.6 % | 25.7 % |
| LSTM + Switch Transformer (model of part 2) | 0.808 | 0.931 | 2.7 % | 15.2 % |
| Hybrid network | 0.835 | 0.938 | 4.0 % | 19.1 % |
| **Boosting + hybrid (average)** | **0.858** | **0.945** | 3.3 % | 19.3 % |

"Infected machines" are their harmless connections, to Microsoft, Mozilla, certificate authorities… They matter: without such examples in training, a model learns to recognise
*the laboratory's infected computer* instead of the malware. In a first version it flagged 74 % of this harmless traffic.

**Test.** 30 other campaigns and 5 other clean machines (mean of 3 runs), then 6 captures of computers in everyday use before they were infected:

| Test | Precision | Recall | F1 | Average precision | False alarms, clean machines | False alarms, infected machines | False alarms, everyday computers |
|---|---|---|---|---|---|---|---|
| Number of connections only | 0.288 | 0.276 | 0.282 | 0.333 | 36.8 % | 25.2 % | 26.2 % |
| Random forest | 0.853 | 0.963 | 0.905 | 0.947 | 4.4 % | 50.9 % | 32.6 % |
| Gradient boosting | 0.873 | 0.962 | 0.915 | 0.963 | 3.6 % | 44.1 % | 38.8 % |
| LSTM + Switch Transformer | 0.882 | 0.857 | 0.869 | 0.948 | 2.9 % | 36.8 % | 40.1 % |
| Hybrid network | 0.878 | 0.903 | 0.890 | 0.949 | 3.3 % | 38.1 % | 42.5 % |
| **Boosting + hybrid** | 0.878 | 0.937 | **0.907** | 0.962 | 3.2 % | 42.3 % | 40.0 % |

- **Better than the original network**: +0.01 to +0.19 F1 (95 % interval, drawing whole campaigns at random).
- **Not better than simpler models.** Boosting alone does as well, and the advantage over a random forest is not significant (−0.002 to +0.033).
- **The F1 hides the main weakness.** Its benign examples are mostly the laboratory's clean machines, which are easy. The two last columns show the difficult ones.
- The F1 is uncertain: its 95 % interval is 0.80 to 0.96, because 30 campaigns are few.

**Adding everyday computers to the training set.** Each one is tested by a model trained with the others, never with itself:

| | False alarms, everyday computers: before → after | F1 on the test campaigns: before → after |
|---|---|---|
| Random forest | 32.6 % → **12.8 %** | 0.905 → 0.876 |
| Gradient boosting | 38.8 % → 16.4 % | 0.915 → 0.876 |
| LSTM + Switch Transformer | 40.1 % → 20.8 % | 0.869 → 0.864 |
| Hybrid network | 42.5 % → 20.0 % | 0.890 → 0.877 |
| **Boosting + hybrid** | 40.0 % → 17.0 % | 0.907 → **0.896** |

From one computer to another it varies from 10 % to 37 %. The variety of *normal* traffic is what the model lacks most.

**Does more data help?** Yes. Boosting, validation, 4 random draws of campaigns:

| Malware campaigns in training | 3 | 6 | 12 | 24 | 48 |
|---|---|---|---|---|---|
| F1 | 0.17 | 0.31 | 0.56 | 0.73 | 0.84 |
| Recall | 0.10 | 0.19 | 0.40 | 0.61 | 0.78 |

**Another dataset.** Trained on part 1 without the campaigns that contact a server of part 2 (81 campaigns left), tested on part 2 (1,029 pairs, 152 malicious), whose
flows were measured by another tool: the final model finds **99 %** of the malicious pairs, with a precision of 0.63 and an average precision of 0.925. The threshold
does not transfer (too many alarms), the ranking does.

### Part 2: original experiment

The malicious traffic of this dataset is labelled `APT` (advanced persistent threat), and this part keeps the name. It is not accurate: 121 of its 143 public malicious addresses also appear in
captures of Emotet, TrickBot or Dridex, which are banking trojans and botnets.

F1 is 0.97 when the test traffic resembles the training traffic, and **0.84 on attack campaigns the model has never seen**. In that second, more realistic case it is no better than
counting the flows between two addresses.

#### Full dataset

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
  against 6 for benign ones (the baseline counts up to 100, like the network). Much of it is how long each capture lasted, see part 1.
- **The neural network does not clearly beat a random forest** on new campaigns: slightly better F1, lower average precision.
- **The GAN brings no measurable gain.** Without it, F1 is 0.962 in test 2 (with: 0.974) and 0.859 in test 3 (with: 0.843), all within the variation between runs.

The first version of this project, still in the [notebook](notebook_file/LA_LST.ipynb), reported an F1 of 0.979. That number was optimistic: flows were chosen using their labels, also
in the test set, and the test score was displayed after every epoch.

#### Sample dataset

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

# Part 1. The dataset is in the repository; 2 to 10 minutes each on a CPU
python campaigns.py validate
python campaigns.py test
python campaigns.py users
python campaigns.py curve

# Build the dataset again from the public logs (1.6 GB, about 40 minutes)
python collect.py --logs data/zeek --tranco data/top-1m.csv

# Part 2. The sample, about 2 minutes on a CPU
python main.py --data sample/sample_data.csv --max-flows 30 --seeds 0 1 2 3 4 --out results/sample

# Part 2 on the full dataset, 10 to 20 minutes each on a CPU
python main.py --data data/flowFeatures.csv --seeds 0 1 2 3 4 --out results/all_flows
python main.py --data data/flowFeatures.csv --seeds 0 1 2 3 4 --out results/tcp --tcp-only
python main.py --data data/flowFeatures.csv --seeds 0 1 2 3 4 --out results/tcp_new_campaigns --tcp-only --folds 3
python cross_dataset.py --data data/flowFeatures.csv

python -m pytest
```

`--help` lists the options of each program.

## Method, part 1

1. **Logs.** The [Stratosphere Laboratory](https://www.stratosphereips.org/datasets-malware) publishes captures of machines infected on purpose, of clean machines, and of
   machines used normally then infected. `collect.py` downloads the beginning of their [Zeek](https://zeek.org) connection logs, never the malware.
2. **Labels**, inferred from the situation:

   | Example | Label |
   |---|---|
   | Clean machine | benign |
   | Infected machine → Microsoft, Mozilla, certificate authorities… | benign |
   | Infected machine → server whose name is not among the 100,000 most popular sites ([Tranco](https://tranco-list.eu)) | malicious |
   | Infected machine → other popular site | left out: it could be either |
   | Everyday computer, server first contacted before the infection | benign, not used to choose the model |

3. **One hour.** Only the first hour after the first contact is used, only if the recording covers it entirely, and only TCP pairs that exchanged data both ways.
4. **Two views of a pair** (`utils/behaviour.py`): the sequence of connections (at most 60, 8 numbers each), and 45 features of the hour: rhythm of the visits, volumes, share of
   unanswered connections, how similar the connections are… No address, name or date is given to the model.
5. **Hybrid network** (`models/hybrid_model.py`): the LSTM + Switch Transformer of part 2 reads the sequence, a small layer reads the 45 features, and both are joined before the decision. Its
   probability is averaged with that of gradient boosting.
6. **Test set.** One campaign in three was drawn before any training; `dataset/test_captures.txt` lists the captures. It was scored twice: once with a first
   version, whose weakness on infected machines led to adding their harmless traffic to training, and once with the final one. The everyday computers were scored for the first time with the final
   version; adding them to training was decided after seeing that result, and that experiment
   scores the test set again.

## Method, part 2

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
| `collect.py`, `campaigns.py`, `cross_dataset.py` | Part 1: build the dataset, compare the models, test on the dataset of part 2 |
| `main.py` | Command line: split, augment, train, test, report |
| `train.py` | Training loop, early stopping, metrics |
| `baselines.py` | From "always APT" to a random forest, on the same splits |
| `models/` | Classifier, mixture of experts, GAN |
| `utils/` | Cleaning, splitting, sequences, plots |
| `tests/` | Among others: labels cannot influence the input, no pair in two sets, best epoch restored |

## Data

- **Part 1**: `dataset/campaigns.npz` contains the computed features, the labels, the capture names and the malicious servers' addresses, no raw traffic. Source: Garcia, Sebastian. *Malware Capture Facility Project*,
  https://stratosphereips.org. List of popular sites: [Tranco](https://tranco-list.eu).
- **Part 2**: also from the Stratosphere Laboratory, converted with CICFlowMeter. To use your own capture, produce a CSV with the columns of `sample/sample_data.csv`; `Label` is `APT` or `BENIGN`.

## Limits

Part 1:

- Labels are inferred, nobody checked them one by one. A harmless but little-known site visited by an infected machine counts as malicious.
- Too many false alarms for real use, see the results. Everyday computers are only 6 captures, and the malware they receive later is not evaluated.
- Most captures date from 2013 to 2018. More recent malware may behave differently.
- TCP only, and only servers that answered: malware that uses DNS or UDP is not covered.

Part 2:

- Few independent examples: the 241 APT pairs form 14 groups of linked attacks, one of which has 131 pairs, and 94 % of the benign TCP pairs come
  from 3 machines. Test 3 is therefore a rough estimate, and more campaigns would be needed for a precise one.
- The epoch is chosen on validation pairs that come from the training campaigns, also in test 3.
- The probability threshold (0.6) was chosen by hand. Average precision is reported because it does not depend on it.

For research purposes. Check the licences of the datasets and of CICFlowMeter before any commercial use.

# LA-LST: detecting malware traffic with transformers

Finds the traffic that malware sends to its servers, from connection logs only: how often two machines talk, how much and at what rhythm, never the content.

The project has two parts:

| | Part 1: many campaigns | Part 2: original experiment |
|---|---|---|
| Data | 229 public captures, 93 malware campaigns, included in `dataset/` | 1 dataset, 14 groups of linked attacks, not included |
| One example | what a machine and a server did during **one hour** | up to 100 flows between two addresses |
| Model | LA-LST 2, a transformer, compared with gradient boosting | LSTM + Switch Transformer, GAN |
| Code | `collect.py`, `campaigns.py`, `cross_dataset.py` | `main.py` |

A *campaign* is a set of captures of the same malware, or that contact the same malicious server.

## Results

**Short version.** On all 93 malware campaigns together, **LA-LST 2 averaged with TabICL** (a transformer pretrained on synthetic tables) **beats
gradient boosting**: F1 0.888 against 0.871, 95 % interval of the gain +0.002 to +0.038, with a rule written down before the run. LA-LST 2 alone, a transformer
designed for this data, clearly improves on the original LA-LST but only matches boosting. The gain is small, the 30 test campaigns alone did not show it, and on
computers in everyday use every model raises far too many false alarms (at best 12.8 % of the servers they contact). This is a study, not a product.

### Part 1: many campaigns

**Why.** In part 2 counting flows was as good as the neural network. One reason: infected machines had been recorded for weeks (median 386 hours per pair) and normal
ones for minutes (0.1 hour), so the *length of the recording* gave the answer away. Here every pair is observed for exactly one hour, and counting connections alone falls to an F1 of 0.28.

**LA-LST 2** (`models/connection_transformer.py`). Half of the pairs have 3 connections or fewer, too short for an LSTM to be useful.

```
connections (at most 60) -> values cut into bins -> tokens + [CLS] -> transformer ─┐
                                                                                   ├─> 16 small classifiers sharing their weights -> mean
45 behaviour features    -> values cut into bins -> one small vector per feature ──┘
```

- **Bins**: a plain network treats 517 and 520 bytes as almost equal. Cutting each value into ranges lets it react to a precise size, as decision trees do.
- **Against learning the campaigns by heart**: half of the connections are hidden during training, the network must guess the behaviour of the whole hour from the visible ones,
  and examples are blended two by two.

**Choosing the model.** 5-fold cross-validation on the training campaigns, a campaign never on both sides, repeated with 3 different divisions:

| Validation | F1 | Average precision | False alarms, clean machines | False alarms, infected machines |
|---|---|---|---|---|
| Number of connections only | 0.465 | 0.464 | 41.9 % | 15.2 % |
| Random forest | 0.828 | 0.930 | 4.7 % | 18.6 % |
| Gradient boosting | 0.857 | 0.937 | 3.3 % | 24.6 % |
| LA-LST (model of part 2, without GAN) | 0.804 | 0.923 | 3.8 % | 16.2 % |
| **LA-LST 2** | 0.869 | 0.941 | 3.0 % | 28.9 % |

LA-LST 2 is ahead of boosting in each of the 3 divisions, in F1 and in average precision. About 60 variants were compared this way, which makes its score optimistic. What the variants showed:

- Adding an LSTM and the Switch mixture of experts of the original model changed nothing measurable: F1 0.872 with or without them.
- A larger transformer was not better (F1 0.867 against 0.870).
- Boosting was tuned too: the best of 15 settings is used.

"Infected machines" are their harmless connections, to Microsoft, Mozilla, certificate authorities… They matter: without such examples in training, a model learns to recognise
*the laboratory's infected computer* instead of the malware. In a first version it flagged 74 % of this harmless traffic.

**Test.** 30 other campaigns and 5 other clean machines (mean of 3 runs), then 6 captures of computers in everyday use before they were infected:

| Test | Precision | Recall | F1 | Average precision | False alarms, clean machines | False alarms, infected machines | False alarms, everyday computers |
|---|---|---|---|---|---|---|---|
| Number of connections only | 0.288 | 0.276 | 0.282 | 0.333 | 36.9 % | 25.2 % | 26.2 % |
| Random forest | 0.853 | 0.963 | 0.905 | 0.947 | 4.4 % | 50.9 % | 32.6 % |
| Gradient boosting | 0.873 | 0.965 | 0.917 | 0.964 | 3.4 % | 46.2 % | 36.5 % |
| LA-LST (model of part 2, without GAN) | 0.882 | 0.857 | 0.869 | 0.948 | 2.9 % | 36.8 % | 40.1 % |
| **LA-LST 2** | 0.864 | 0.931 | 0.896 | 0.951 | 3.5 % | 48.0 % | 48.7 % |

F1 advantage of LA-LST 2, 95 % interval (drawing whole campaigns at random):

| Over | Interval | |
|---|---|---|
| LA-LST | +0.006 to +0.170 | better |
| Random forest | −0.014 to +0.027 | no clear difference |
| Gradient boosting | −0.029 to +0.009 | no clear difference, boosting ahead |

The F1 hides the main weakness: its benign examples are mostly the laboratory's clean machines, which are easy. The two last columns show the difficult ones.

**Second attempt: averaging 5 copies** (`python campaigns.py seeds`). A network trained twice with different random starts makes different mistakes; averaging the
probabilities of several copies usually helps. LA-LST 2 and boosting were each trained with 5 seeds. Two candidates: **A**, the mean of the 5 LA-LST 2, and **B**,
the mean of A and of the 5 boosting models. The rule was written down before any test prediction was read: the candidate with the higher validation F1 is
compared once with boosting (also 5 seeds) on the test campaigns, and the result is reported whatever it is. This uses the test set a second time.

| 5 seeds each | Validation F1 | Validation average precision | Test F1 | Test average precision | Test F1 advantage over boosting, 95 % interval |
|---|---|---|---|---|---|
| Gradient boosting | 0.858 | 0.938 | 0.912 | 0.965 | |
| **A: LA-LST 2** (chosen) | 0.872 | 0.946 | 0.901 | 0.954 | −0.062 to +0.013 |
| B: LA-LST 2 + boosting | 0.870 | 0.946 | 0.915 | 0.963 | −0.010 to +0.014 |

Same pattern as before: ahead in validation, behind on the test campaigns, and the difference is within the uncertainty of 30 campaigns. B did best on the
test set, but it was not the candidate chosen beforehand, and its lead (+0.003) is far smaller than its interval: choosing it now would be choosing by the test set.

**Third attempt: a pretrained transformer for tables** (`python campaigns.py foundation`). [TabICL](https://arxiv.org/abs/2602.11139) (2026) is a transformer
pretrained on millions of synthetic tables. It is not trained on our data: it reads the training pairs as examples and predicts the others in one pass, a little like a
language model answering from examples in its prompt. Tabular models of this kind lead current benchmarks. Same protocol as above: candidates and rule written down
before any test prediction, the better one in validation (C1) compared once with boosting. The test campaigns are used for the third time here; part 2 below for the first time to judge a choice.

| 5 seeds for LA-LST 2 and boosting | Validation F1 | Validation average precision | Test F1 | Test F1 advantage over boosting, 95 % interval | False alarms, infected machines | False alarms, everyday computers | F1 on part 2 |
|---|---|---|---|---|---|---|---|
| Gradient boosting | 0.858 | 0.938 | 0.912 | | 48.0 % | 36.5 % | 0.712 |
| LA-LST 2 | 0.872 | 0.946 | 0.901 | −0.062 to +0.013 | 46.5 % | 48.2 % | 0.742 |
| TabICL | 0.876 | 0.945 | 0.897 | −0.068 to +0.011 | 59.8 % | 54.3 % | 0.578 |
| **C1: LA-LST 2 + TabICL** (chosen) | **0.882** | **0.950** | 0.906 | −0.030 to +0.008 | 55.1 % | 50.8 % | 0.698 |

C1 is the best model in validation, ahead of boosting in each of the 3 divisions (0.880 to 0.883 against 0.857 to 0.860), and it still loses on the test campaigns and on part 2.
The two columns of false alarms show why: TabICL raises many more alarms on traffic unlike its examples (harmless connections of infected machines, everyday computers,
another measuring tool). Validation campaigns resemble the training ones more than new campaigns do, and boosting copes best with the difference. On part 2, averaging 5
copies of LA-LST 2 helps it (F1 0.742, average precision 0.847 against 0.772 for one copy), but that was not the candidate chosen.

Also measured in validation, with scripts that are not in this repository: CatBoost 0.855, LightGBM 0.849, RealMLP 0.818, TabM 0.803 (F1), none of them better
than boosting; and fine-tuning TabICL on our data on a GPU, which changed nothing (0.874 with and without, same examples).

**All 93 campaigns together** (`python campaigns.py pooled`). The test set is a random draw of 30 campaigns: an F1 difference of 1 point between two models
is within its noise, which is why the comparisons above keep ending in "no clear difference". Here the training and test campaigns are put together and the models
above, with no setting changed, are scored out of fold: 5 folds by campaign, 3 divisions, three times as many campaigns as the test set. Rule written down before the
run: C1 is called better than boosting only if the whole 95 % interval of its F1 advantage is above 0.

| 93 campaigns, 8,850 pairs | Precision | Recall | F1 | F1 by division | Average precision | False alarms, infected machines | F1 advantage over boosting, 95 % interval |
|---|---|---|---|---|---|---|---|
| Gradient boosting (5 seeds) | 0.919 | 0.828 | 0.871 | 0.877 / 0.869 / 0.868 | 0.946 | 27.4 % | |
| LA-LST 2 (5 seeds) | 0.919 | 0.819 | 0.866 | 0.874 / 0.861 / 0.864 | 0.947 | 29.9 % | −0.028 to +0.018 |
| TabICL | 0.898 | 0.877 | 0.888 | 0.890 / 0.882 / 0.891 | 0.953 | 42.5 % | −0.003 to +0.044 |
| **C1: LA-LST 2 + TabICL** | 0.912 | 0.866 | **0.888** | 0.892 / 0.886 / 0.887 | **0.954** | 35.5 % | **+0.002 to +0.038** |
| B: LA-LST 2 + boosting | 0.925 | 0.831 | 0.875 | 0.880 / 0.875 / 0.871 | 0.951 | 27.5 % | −0.003 to +0.015 |

**C1 is better than boosting by the rule**: ahead in each division, in F1 and in average precision, and the interval does not contain 0, if only just. What to keep in mind:

- C1 was designed by validation on 63 of these 93 campaigns, after about 70 variants, so its score is somewhat optimistic. Boosting was tuned too (15 settings).
- On the 30 test campaigns alone it was 0.006 behind, and on the dataset of part 2 it was behind as well (0.698 against 0.712).
- It finds more malicious servers (recall 0.866 against 0.828) at the price of more false alarms on harmless traffic of infected machines (35.5 % against 27.4 %)
  and on everyday computers (50.8 % against 36.5 % on the test captures).
- The gain comes from TabICL, not from LA-LST 2, which on its own is level with boosting here.
- Here LA-LST 2 was trained on a GPU (Colab); the code is the same as on a CPU, the numbers differ slightly.

**Adding everyday computers to the training set.** Each one is tested by a model trained with the others, never with itself:

| | False alarms, everyday computers: before → after | F1 on the test campaigns: before → after | Average precision after |
|---|---|---|---|
| Random forest | 32.6 % → 12.8 % | 0.905 → 0.876 | 0.942 |
| Gradient boosting | 36.5 % → 16.0 % | 0.917 → 0.888 | 0.953 |
| LA-LST (model of part 2, without GAN) | 40.1 % → 20.8 % | 0.869 → 0.864 | 0.922 |
| **LA-LST 2** | 48.7 % → 12.8 % | 0.896 → 0.873 | 0.933 |

LA-LST 2 gains the most: with a random forest it has the fewest false alarms, but it finds fewer malicious servers than boosting. From one everyday computer to another its rate goes from 7 % to 23 %.
The variety of *normal* traffic is what the models lack most.

**Does more data help?** Yes. Boosting, validation, 4 random draws of campaigns:

| Malware campaigns in training | 3 | 6 | 12 | 24 | 48 |
|---|---|---|---|---|---|
| F1 | 0.18 | 0.30 | 0.55 | 0.74 | 0.85 |
| Recall | 0.11 | 0.18 | 0.39 | 0.61 | 0.78 |

**Another dataset.** Trained on part 1 without the campaigns that contact a server of part 2 (81 campaigns left), tested on part 2 (1,029 pairs, 152 malicious), whose
flows were measured by another tool:

| | Precision | Recall | F1 | Average precision |
|---|---|---|---|---|
| Random forest | 0.614 | 0.943 | 0.743 | 0.883 |
| Gradient boosting | 0.561 | 0.963 | 0.709 | 0.873 |
| LA-LST (model of part 2, without GAN) | 0.554 | 0.978 | 0.706 | 0.844 |
| **LA-LST 2** | 0.574 | 0.950 | 0.715 | 0.772 |

All of them find about 95 % of the malicious pairs with too many false alarms. LA-LST 2 ranks the pairs less well than the others here.

An earlier version of this repository averaged boosting with a hybrid of the LSTM and the behaviour features: F1 0.907 on the test campaigns and 0.770 on this other dataset (commit `f731c81`).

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

# Part 1. The dataset is in the repository; 10 to 30 minutes each on a CPU
python campaigns.py validate
python campaigns.py test
python campaigns.py users
python campaigns.py curve
python campaigns.py seeds
python campaigns.py foundation   # needs tabicl, about an hour on 16 cores and 16 GB
python campaigns.py pooled       # about 50 minutes on a free Colab T4 GPU

# Build the dataset again from the public logs (1.6 GB, about 40 minutes)
python collect.py --logs data/zeek --tranco data/top-1m.csv

# Part 2. The sample, about 2 minutes on a CPU
python main.py --data sample/sample_data.csv --max-flows 30 --seeds 0 1 2 3 4 --out results/sample

# Part 2 on the full dataset, 10 to 20 minutes each on a CPU
python main.py --data data/flowFeatures.csv --seeds 0 1 2 3 4 --out results/all_flows
python main.py --data data/flowFeatures.csv --seeds 0 1 2 3 4 --out results/tcp --tcp-only
python main.py --data data/flowFeatures.csv --seeds 0 1 2 3 4 --out results/tcp_new_campaigns --tcp-only --folds 3
python cross_dataset.py --data data/flowFeatures.csv
python cross_dataset.py --data data/flowFeatures.csv --foundation --out results/campaigns/cross_dataset_foundation.json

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
5. **LA-LST 2** reads both, as described above. It is trained for 25 epochs on all the training pairs; both classes, and the rare harmless traffic of infected machines, are given more weight.
6. **Test set.** One campaign in three was drawn before any training; `dataset/test_captures.txt` lists the captures. It was not used to design LA-LST 2, which was scored on it once,
   after its design was fixed. The test set itself is not new: two earlier versions of the project had been scored on it, and so had boosting. Adding the everyday computers to training was decided
   after a first look at their false alarms.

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

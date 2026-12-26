# Malware traffic transformer

Finds the connections that infected machines make to malware servers, from connection logs only: how often a machine talks to a server, how much, and at what rhythm,
never the content. The detector averages two transformers and is compared with the usual strong baselines for this kind of data, gradient boosting and a random forest.

## Results

**Main comparison: all 93 malware campaigns** (`python campaigns.py compare`). Each model is trained on 4/5 of the campaigns and scored on the other 1/5, five times,
so that every pair is scored by a model that never saw its campaign. Repeated with 3 different divisions. 8,850 pairs.

| Model | Precision | Recall | F1 | Average precision | False alarms, harmless traffic of infected machines | False alarms, everyday computers | F1 advantage over boosting, 95 % interval |
|---|---|---|---|---|---|---|---|
| Random forest | 0.911 | 0.800 | 0.852 | 0.941 | 25.8 % | 28.9 % | −0.027 to −0.008 |
| Gradient boosting | 0.919 | 0.828 | 0.871 | 0.946 | 27.4 % | 31.4 % | |
| Connection Transformer | 0.919 | 0.818 | 0.866 | 0.947 | 29.9 % | 44.8 % | −0.028 to +0.018 |
| TabICL | 0.898 | 0.877 | 0.888 | 0.953 | 42.4 % | 52.5 % | −0.003 to +0.044 |
| **Detector** (mean of the two transformers) | 0.912 | 0.866 | **0.888** | **0.954** | 35.5 % | 48.1 % | **+0.002 to +0.038** |

- **The detector beats boosting**: F1 0.888 against 0.871, ahead in each of the 3 divisions (0.887 to 0.892 against 0.868 to 0.877) and in average precision.
  The rule was written down before the first run: "better" only if the whole 95 % interval of the advantage is above 0. It is, just.
- **It finds more malicious servers** (recall 0.866 against 0.828), **at the price of more false alarms** on normal traffic unlike its examples:
  48 % of the servers contacted by everyday computers against 31 % for boosting. No model here is ready for real use.
- The gain comes from combining the two: each transformer alone is not clearly better than boosting.

**Two other checks, where the detector is not better**:

| F1 | Validation, 63 training campaigns | Test, 30 campaigns kept aside | Other dataset, other measuring tool |
|---|---|---|---|
| Random forest | 0.824 | 0.905 | **0.739** |
| Gradient boosting | 0.858 | **0.912** | 0.712 |
| Connection Transformer | 0.871 | 0.904 | 0.717 |
| TabICL | 0.875 | 0.895 | 0.578 |
| **Detector** | **0.880** | 0.904 | 0.691 |

- **Validation** (`python campaigns.py validate`) is where the detector was designed, about 70 variants: its lead there is optimistic. Boosting was tuned too (best of 15 settings).
- **Test** (`python campaigns.py test`): the detector is 0.008 behind boosting, interval −0.040 to +0.008. 30 campaigns cannot tell apart two models 1 point apart;
  that is why the main comparison uses all 93. The test campaigns are part of them.
- **Other dataset**: 1,029 pairs, 152 malicious, from other captures converted by CICFlowMeter instead of Zeek, not included (private).
  Trained on the 81 campaigns that share no server with it. All models find about 95 % of the malicious pairs with far too many false alarms; TabICL suffers most.

## Data

**Source.** All data comes from the public captures of the [Stratosphere Laboratory](https://www.stratosphereips.org/datasets-malware)
(CTU, Malware Capture Facility Project, https://mcfp.felk.cvut.cz/publicDatasets/): machines infected on purpose (`CTU-Malware-Capture-Botnet-*`), clean machines
(`CTU-Normal-*`), and computers used normally by people, later infected (`CTU-Mixed-Capture-*`). Only the beginning of their [Zeek](https://zeek.org) connection logs was used,
never the packets nor the malware. `collect.py` downloads them and builds `dataset/campaigns.npz` (not included in this repository);
`dataset/test_captures.txt` lists the captures of that source that form the test set.

**One example** is a pair *(machine, server)* observed during exactly one hour, from its first connection. Only TCP pairs that exchanged data both ways.

**Labels**, inferred from the situation, nobody checked them one by one:

| Pair | Label |
|---|---|
| Clean machine → any server | benign |
| Infected machine → Microsoft, Mozilla, certificate authorities… ("harmless traffic of infected machines") | benign |
| Infected machine → server whose name is not among the 100,000 most popular sites ([Tranco](https://tranco-list.eu)) | malicious |
| Infected machine → other popular site | left out: it could be either |
| Everyday computer → server first contacted before the infection | benign, used only to count false alarms |

**Size.** A *campaign* is a set of captures of the same malware, or that contact the same malicious server. A campaign is never on both sides of a split.

| | Malicious pairs | Benign, infected machines | Benign, clean machines | Malware campaigns |
|---|---|---|---|---|
| Training set | 3,050 | 440 | 3,287 | 63 |
| Test set (drawn once, before any training) | 714 | 127 | 1,232 | 30 |
| Everyday computers (6 captures, 5 people) | | | 3,860 | |

**What the models see**, computed by `utils/behaviour.py`; no address, name, port number or date:

- the **sequence of connections** of the hour, at most 60, each with 8 numbers: bytes and packets each way, duration, time since the previous one, web port or not, answered or not;
- **45 features of the hour**: number of connections and of active minutes, regularity of the waits between connections, share of unanswered or empty connections,
  sizes and durations (median, spread, extremes), ratio of bytes sent to bytes received…

Half of the pairs have 3 connections or fewer.

## Detector

```
connections of the hour ─> Connection Transformer (trained here) ─┐
                                                                   ├─> mean of the two probabilities
45 features of the hour ─> TabICL (pretrained, not trained here) ─┘
```

**Connection Transformer** (`models/connection_transformer.py`), written for this data:

```
connections (at most 60) -> values cut into bins -> tokens + [CLS] -> transformer ─┐
                                                                                   ├─> 16 small classifiers sharing their weights -> mean
45 features of the hour  -> values cut into bins -> one small vector per feature ──┘
```

- **Bins**: a plain network treats 517 and 520 bytes as almost equal. Cutting each value into ranges lets it react to a precise size, as decision trees do
  ([Gorishniy et al.](https://arxiv.org/abs/2203.05556)).
- **Against learning the campaigns by heart**: half of the connections are hidden during training, the network must also guess the features of the hour from the visible ones,
  and examples are blended two by two (mixup). 25 epochs, moving average of the weights, 5 copies with different seeds averaged.
- 2 layers of width 48, about 160,000 parameters: a larger transformer was not better.

**TabICL** ([arXiv 2602.11139](https://arxiv.org/abs/2602.11139), 2026) is a transformer pretrained on millions of synthetic tables. It is not trained on this data: it reads the training
pairs as examples and predicts the others in one pass, a little like a language model answering from examples in its prompt.

**Why the mean helps.** The two read different things (the sequence, the summary of the hour) and make different mistakes. Boosting and the random forest read the 45 features.

**Baselines**: scikit-learn's `HistGradientBoostingClassifier` (best of 15 settings in validation) and `RandomForestClassifier` (300 trees), 5 seeds each, averaged.
All models give more weight to the rare harmless traffic of infected machines: without it, a model learns to recognise *the laboratory's infected computer* instead of the malware.

## Usage

```bash
pip install -r requirements.txt

# Build dataset/campaigns.npz from the public logs (1.6 GB, about 40 minutes); --tranco: https://tranco-list.eu/top-1m.csv.zip, unzipped
python collect.py --logs data/zeek --tranco data/top-1m.csv

python campaigns.py compare   # main table; about 50 minutes on a free Colab T4 GPU
python campaigns.py validate
python campaigns.py test
```

Results are written to `results/`. On a CPU the Connection Transformer gives slightly different numbers than on a GPU.

| Path | Content |
|---|---|
| `collect.py` | Download the logs, label the pairs, form the campaigns, split |
| `utils/behaviour.py` | One hour of a pair → sequence of connections + 45 features |
| `models/connection_transformer.py` | Connection Transformer |
| `campaigns.py` | Training of every model, the three evaluations |
| `dataset/test_captures.txt` | Captures of the public source that form the test set |
| `results/` | Numbers of the README: `compare`, `validate`, `test`, and the other dataset |

## Limits

- Labels are inferred: a harmless but little-known site visited by an infected machine counts as malicious.
- Too many false alarms on everyday computers for real use. The variety of normal traffic is what the models lack most; only 6 such captures are public here.
- Most captures date from 2013 to 2018. More recent malware may behave differently.
- TCP only, and only servers that answered: malware that uses DNS or UDP is not covered.
- The detector's lead is small and holds on the 93 campaigns, not on the 30 test campaigns alone nor on the other dataset.

## History

This repository started as an LSTM + Switch Transformer (mixture of experts) with GAN augmentation, on one CICFlowMeter dataset. On that dataset, counting flows did as well,
because infected machines had been recorded for weeks and normal ones for minutes. Hence the one-hour pairs and the campaigns above. The original model and every
intermediate study are kept in the history: [commit `185ccd0`](../../tree/185ccd04f8845a43b65f1a4c1250d93b30591af7).

Data: Garcia, Sebastian. *Malware Capture Facility Project*, https://stratosphereips.org. For research purposes; check the licences of the datasets before any other use.

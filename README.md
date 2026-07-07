# LA-LST: LSTM + Switch Transformer for APT Attack Detection

> A deep learning pipeline that detects **Advanced Persistent Threat (APT)** activities in network traffic by combining flow-based features, GAN-based data augmentation, and an ensemble of LSTM and Switch Transformer (Mixture-of-Experts).

---

## Table of Contents

1. [Overview](#overview)
2. [Dataset](#dataset)
3. [Project Structure](#project-structure)
4. [Installation](#installation)
5. [Usage](#usage)
6. [Model Components](#model-components)
7. [References](#references)

---

## Overview
This project focuses on **detecting Advanced Persistent Threat (APT)** activities in network traffic by **extracting flow-based features** and training deep learning models for classification task.
---

## Feature Extraction with CICFlowMeter
We used **CICFlowMeter** to extract statistical features from raw packet capture files (`.pcap`).

- **Data source**: [Stratosphere Laboratory datasets ](https://www.stratosphereips.org/datasets-malware) 
- **Tool:** [CICFlowMeter](https://github.com/ahlashkari/CICFlowMeter)

You can see some samples about dataset in "sample" folder.

## Model Overview
The following models are implemented:
- GAN (Generative Adversarial Network): for generating synthetic network flow data (unbalanced dataset).
- ELModel (Ensemble Learning Model): combines of LSTM and Switch Transformer.

## To training:
Run: `python main.py`


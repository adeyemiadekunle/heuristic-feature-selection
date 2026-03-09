# Automated and Adaptive Feature Selection for Enhancing Machine Learning Performance on Large and Diverse Datasets

A rule-based framework that automatically selects a feature selection strategy based on dataset meta-characteristics.

## Abstract

Feature selection is a critical preprocessing step in machine learning, particularly for high-dimensional datasets where redundant or irrelevant features can degrade model performance and increase computational costs. Despite the availability of numerous feature selection techniques—ranging from fast filter methods to model-specific embedded and wrapper methods—choosing the optimal strategy for a given dataset remains a significant challenge that typically requires domain expertise and iterative experimentation. 

This project introduces a **Heuristic Feature Selection Framework** that automates this algorithm selection process. By profiling dataset meta-characteristics such as the dimensionality ratio (p/n), class imbalance, feature correlation, variance structure, and sparsity, the framework employs a rule-based meta-learning approach to dynamically recommend and apply the most appropriate feature selection strategy. This automated system provides an adaptive, unified pipeline that simplifies the data preprocessing phase, reduces manual intervention, and consistently yields high-quality feature subsets across diverse machine learning tasks.

## Overview

Feature selection is critical for high-dimensional datasets but choosing the correct method often requires expert knowledge.

This project proposes a **heuristic-based meta-learning framework** that:

1. Profiles dataset characteristics
2. Applies rule-based heuristics
3. Automatically selects a feature selection strategy
4. Returns the selected feature subset

The system dynamically selects between:

* Filter methods
* Wrapper methods
* Embedded methods

depending on dataset properties.

## Framework

The framework profiles:

* dimensionality ratio (p/n)
* class imbalance
* feature correlation
* variance structure
* sparsity

Based on these characteristics, it selects an appropriate feature selection strategy.

Example decision rules:

| Dataset property                   | Strategy                             |
| ---------------------------------- | ------------------------------------ |
| High dimensional (p/n > threshold) | Filter (F-test / mutual information) |
| High feature correlation           | Embedded (L1 logistic regression)    |
| Otherwise                          | Wrapper (RFE)                        |

## Installation

```bash
git clone https://github.com/YOURNAME/heuristic-feature-selection.git
cd heuristic-feature-selection
pip install -e .
```

## Usage

```python
from heuristic_fs.heuristic_feature_selector import HeuristicFeatureSelector

selector = HeuristicFeatureSelector(verbose=True)

result = selector.fit_transform(X, y)

print(result.selected_features)
print(result.meta_profile)
```

## Experiments

Experiments comparing the heuristic selector against baseline feature selection methods are available in:

```
experiments/experiment.ipynb
```

## Research Contribution

This work proposes:

* A **meta-feature driven heuristic selection strategy**
* Automatic adaptation to dataset characteristics
* A unified interface for feature selection

## Citation

If you use this work:

```
@thesis{Adeyemi Adekunle,
  title={Automated and Adaptive Feature Selection for Enhancing Machine Learning Performance on Large and Diverse Datasets},
  author={Adeyemi Adekunle},
  year={2025}
}
```

import os
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from heuristic_fs.heuristic_feature_selector import HeuristicFeatureSelector

def main():
    print("Generating synthetic benchmarking dataset...")
    # Generate a random high-dimensional dataset
    X, y = make_classification(
        n_samples=500,
        n_features=100,
        n_informative=10,
        n_redundant=10,
        random_state=42
    )

    X = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(100)])

    print(f"Dataset shape: {X.shape}")
    print("-" * 50)

    # Initialize the Heuristic Feature Selector
    selector = HeuristicFeatureSelector(verbose=True)

    # Fit and transform
    print("Running Heuristic Feature Selection...")
    result = selector.fit_transform(X, y)

    # Display results
    print("-" * 50)
    print("Benchmarking Results:")
    print(f"Original n_features: {result.n_features_before}")
    print(f"Selected n_features: {result.n_features_after}")
    print(f"Selected Strategy Family: {result.fs_family}")
    print(f"Selected Strategy Method: {result.fs_method}")
    print(f"Reduction Ratio: {(1 - result.n_features_after / result.n_features_before):.2%}")
    print(f"Selected Features List: {result.selected_features[:10]}...")

if __name__ == "__main__":
    main()

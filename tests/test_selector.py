import pandas as pd
import numpy as np
from heuristic_fs import HeuristicFeatureSelector

def test_selector_runs():
    """
    Test that the HeuristicFeatureSelector can successfully fit and transform
    a random pandas DataFrame.
    """
    # Create random data
    np.random.seed(42)
    X = pd.DataFrame(np.random.rand(100, 20), columns=[f"f_{i}" for i in range(20)])
    y = np.random.randint(0, 2, 100)

    # Initialize and fit
    selector = HeuristicFeatureSelector(verbose=False)
    result = selector.fit_transform(X, y)

    # Ensure it performed selection
    assert result.n_features_after > 0
    assert result.n_features_after <= 20
    assert result.selected_features is not None
    assert isinstance(result.selected_features, list)
    assert len(result.selected_features) == result.n_features_after
    
    # Check meta-features are logged
    assert hasattr(result, "meta_profile")
    assert isinstance(result.meta_profile, dict)
    assert "n_samples" in result.meta_profile
    assert "n_features" in result.meta_profile

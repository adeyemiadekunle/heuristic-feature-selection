"""
Utility functions for heuristic feature selection
"""
import pandas as pd
import numpy as np

# Placeholder for potential utility functions
def check_is_dataframe(X):
    if not isinstance(X, pd.DataFrame):
        return pd.DataFrame(X)
    return X

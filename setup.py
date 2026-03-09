from setuptools import setup, find_packages

setup(
    name="heuristic_fs",
    version="0.1.0",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    install_requires=[
        "numpy",
        "pandas",
        "scikit-learn"
    ],
    description="A rule-based feature selection framework that profiles dataset meta-features and automatically selects a feature selection strategy.",
)

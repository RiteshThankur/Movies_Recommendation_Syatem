from setuptools import setup, find_packages

setup(
    name="movie_success_prediction",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "pandas", "numpy", "scikit-learn", "xgboost", "joblib"
    ],
)  
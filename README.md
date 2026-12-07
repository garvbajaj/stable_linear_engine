# Stable Linear Engine

A from-scratch Python implementation of linear regression algorithms and supporting preprocessing and diagnostic tools.

## Overview

Stable Linear Engine is a machine learning project built to understand and implement the mathematical foundations of linear regression without relying on scikit-learn for the core algorithms.

The project currently includes Ordinary Least Squares (OLS), Ridge Regression, polynomial feature expansion, feature standardization, and collinearity diagnostics.

## Features

- **Polynomial Feature Expansion:** Generates polynomial powers of input features up to a specified degree.
- **Feature Standardization:** Applies z-score standardization using training data statistics.
- **Ordinary Least Squares (OLS):** Estimates regression coefficients using the closed-form solution.
- **Ridge Regression:** Implements L2 regularization, with the intercept excluded from the penalty.
- **Collinearity Diagnostics:** Uses determinant and singular value decomposition (SVD)-based condition number analysis to detect potential multicollinearity.
- **Prediction:** Generates predictions using the fitted coefficient vector.
- **Automated Testing:** Uses pytest to verify implementation behavior.

## Project Structure

```text
stable_linear_engine/
│
├── src/
│   ├── __init__.py
│   ├── diagnostics.py
│   ├── models.py
│   └── preprocessing.py
│
├── tests/
│   └── test_solvers.py
│
├── pyproject.toml
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation

Clone the repository:

```bash
git clone YOUR_REPOSITORY_URL
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

## Running Tests

Run the test suite from the project root:

```bash
pytest
```

## Project Scope

This project focuses on understanding the mathematical and implementation details behind linear regression, preprocessing, regularization, and numerical diagnostics.

It is an educational implementation and is not intended to replace mature, production-grade machine learning libraries.

## Technologies

- Python
- NumPy
- Pandas
- pytest

## Author

Developed as a hands-on machine learning implementation project.

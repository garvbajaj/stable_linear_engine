import numpy as np
import pandas as pd
from .diagnostics import check_collinearity as cc
from .preprocessing import PolynomialScaler

class CustomOLS:
    
    def __init__(self):
        self.beta = None
        self.inverse_matrix = None

    def fit(self, X, y):
        cc(X)
        try:
            self.inverse_matrix = np.linalg.inv(X.T @ X)
        except np.linalg.LinAlgError as e:
            raise np.linalg.LinAlgError(f"{e} Inversion Failed") from e
        self.beta = self.inverse_matrix @ (X.T @ y)
        return self.beta

class CustomRidge:
    def __init__(self, alpha: float = 1.0):
        if type(alpha) not in [int, float]:
            raise ValueError("Only Real Numbers are allowed")
        
        elif alpha >= 0 and np.isfinite(alpha):
            self.alpha = alpha
        else:
            raise ValueError("Negative/Infinite Value of alpha is not accepted")
        self.beta = None

    def ident_matrix_formation(self, x):
        n = x.shape[1]
        I = np.identity(n)
        I[0, 0] = 0
        return I
    
    def fit(self, x, y):
        I = self.ident_matrix_formation(x)
        try:
            self.beta = np.linalg.inv((x.T @ x) + (self.alpha * I)) @ (x.T @ y)
            
        except np.linalg.LinAlgError as e:
            raise np.linalg.LinAlgError(f'{e}: matrix is singular') from e
        return self.beta
class Prediction:
    def __init__(self):
        pass
    def predict(self,x,beta):
        x = np.array(x)
        beta = np.array(beta)
        if beta is None or beta.size ==0:
            raise ValueError("Beta can't be empty please call fit() first")
        
        y = x @ beta
        return y

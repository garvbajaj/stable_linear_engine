import pandas as pd
import numpy as np
import sys

#polynomial linear regression
class PolynomialScaler:
    def __init__(self, degree: int = 2, include_bias: bool = True):
        self.beta = None
        if type(degree) == int and degree >= 0:
          self.degree = degree
        else:
          raise TypeError('Only integer whole value is acceptable.')
        if type(include_bias) == bool:
          self.include_bias = include_bias
        else:
          raise TypeError("only boolean values are accepted in [include_bias]")
        self.mean = None
        self.std = None

      #zero-variance check
    def check_variance(self, X):
        caller = sys._getframe(1).f_code.co_name #storing the name of function from where it is called
        zero_var_cols = X.columns[X.var(axis=0) == 0].tolist()
        if zero_var_cols:
          raise ValueError(
              f"[called from '{caller}'] columns with zero variance: {zero_var_cols}"
          )
        print('There is no column with zero variance in the dataframe')
    
    def validation(self, X_train):
        if not isinstance(X_train, pd.DataFrame):
            raise TypeError("X_train is not Dataframe please convert to DF then pass")
    
        if X_train.ndim != 2 or X_train.shape[0] == 0 or X_train.shape[1] == 0: #dimension check
            raise ValueError('The Dimension of the dataset should be more than 1.')
        
        elif X_train.shape[1] != X_train.select_dtypes(include = np.number).shape[1]: #Datatype check
            raise TypeError(f"Unsupported dtype: {X_train.dtypes}. Expected numeric type.")
        
        elif np.any(np.isnan(X_train)) or np.any(np.isinf(X_train)): #empty or infinite check
            raise ValueError('Data contains Non-Numeric values')
        self.check_variance(X_train)
        
    def dimensions_augment(self,x_col):
        x_col = x_col.to_numpy().flatten()
        temp_dict = {0 : np.ones(len(x_col))} if self.include_bias else {}
    
        if self.degree ==0 and temp_dict:
            return pd.DataFrame(temp_dict)
        elif self.degree == 0 and temp_dict =={}:
            raise TypeError('Emtpy DataFrame')
        elif self.degree > 0:
            for i in range(1, self.degree+1):
                temp_dict[i] = list(x_col**i)
        
        return  pd.DataFrame(temp_dict)
    def standardscalar(self, X_train):
        X_train_copy  = X_train.copy()
        if self.degree == 0 and self.include_bias == True:
            return X_train
        elif self.degree == 0 and self.include_bias == False:
            raise ValueError('There is no data in the dataset')
        elif self.degree >=1 and self.include_bias == True:
            i = 0
            temp_lst = []
            while i < X_train.shape[1]:
                temp_lst.append(i)
                i += (self.degree+1)
            X_train = X_train.drop(X_train.columns[list(temp_lst)],axis = 1)
     
        self.check_variance(X_train)
        if self.mean is None and self.std is None:
            self.mean = np.mean(X_train, axis = 0)
            self.std = np.std(X_train, axis = 0)
    
        X_train_zscore = (X_train - self.mean)/self.std
        if self.include_bias == False:
            X_train_copy = X_train_zscore
        else:
            cols = X_train.columns.tolist()
            X_train_copy[cols] = X_train_zscore
        
        return X_train_copy
    
    def fit(self, X_train):
        self.validation(X_train)
        df_lst = []
        for j in range(X_train.shape[1]): #loop over columns
          df_lst.append(self.dimensions_augment(X_train.iloc[:, j]))
        
        x_poly = pd.concat(df_lst, axis = 1, ignore_index = True)
        
        X_train = self.standardscalar(x_poly)
        return X_train
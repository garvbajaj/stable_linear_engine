import warnings
import numpy as np

class SingularMatrixWarning(UserWarning):
  pass

def check_collinearity(x):
  sym_x = x.T @ x
  det_x = np.linalg.det(sym_x)
  s = np.linalg.svdvals(x)
  
  if np.isclose(s.min(),0.0, atol = 1e-08):
    raise SingularMatrixWarning('data contains singular values1')
  k = s.max()/s.min()
  
  if k > 10**4 or np.isclose(det_x, 0):
    raise SingularMatrixWarning('data contains singular values2')
  else:
    return det_x, k



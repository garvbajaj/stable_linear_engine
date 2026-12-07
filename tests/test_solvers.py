import numpy as np
import numpy.testing as npt
import pytest
from sklearn.linear_model import Ridge
from sklearn.linear_model import LinearRegression
from src.models import CustomOLS, CustomRidge, Prediction
from src.diagnostics import SingularMatrixWarning


X = np.array([
    [1, 2],
    [2, 6],
    [3, 6],
    [4, 2]
])
X2 = np.array([
    [1, 1, 2],
    [1, 2, 6],
    [1, 3, 6],
    [1, 4, 2]
])

y = np.array([5, 4, 10, 11])

def test_ols_raises_on_collinear_features() -> None:
    X_collinear = np.array([
        [1, 2, 4],
        [2, 6, 12],
        [3, 6, 12],
        [4, 2, 4]
    ])

    ols_obj = CustomOLS()

    with pytest.raises(SingularMatrixWarning, match="singular"):
        ols_obj.fit(X_collinear, y)

    assert ols_obj.beta is None

def test_ols_coefficients()->None:
    model = LinearRegression(fit_intercept=False)
    model.fit(X2, y)
    model_beta = model.coef_
    
    ols_obj = CustomOLS()
    ols_obj.fit(X2,y)
    assert ols_obj.beta is not None
    assert np.all(np.isfinite(ols_obj.beta))
    np.testing.assert_allclose(model_beta, ols_obj.beta)
    
def Ridge_model():
    model = Ridge(alpha = 1.0)
    model.fit(X,y)
    return np.concatenate([[model.intercept_], model.coef_])

def test_ridge() -> None:
    model_beta = Ridge_model()
    ridge_obj = CustomRidge(alpha = 1.0)
    ridge_obj.fit(X2,y)
    assert ridge_obj.beta is not None
    assert np.all(np.isfinite(ridge_obj.beta))
    npt.assert_allclose(model_beta, ridge_obj.beta)

    
def test_identity_matrix()-> None:
    n = X.shape[1]
    I = np.identity(n)
    I[0,0] = 0
    npt.assert_allclose(CustomRidge().ident_matrix_formation(X), I)

@pytest.mark.parametrize(
    "X, beta, expected",
    [
        # 1. Single observation
        (
            [[2, 3, 4]],
            [1, 2, 3],
            [20]
        ),

        # 2. Multiple observations
        (
            [[1, 2], [3, 4], [5, 6]],
            [2, 3],
            [8, 18, 28]
        ),

        # 3. Negative coefficients and values
        (
            [[2, -3], [-1, 4], [5, -2]],
            [-2, 3],
            [-13, 14, -16]
        ),

        # 4. Polynomial features with intercept
        (
            [[1, 2, 4], [1, 3, 9], [1, 4, 16]],
            [5, 2, 0.5],
            [11, 15.5, 21]
        ),

        # 5. Larger feature matrix
        (
            [
                [1, 2, 3, 4, 5],
                [1, 3, 4, 5, 6],
                [1, 4, 5, 6, 7],
                [1, 5, 6, 7, 8]
            ],
            [2, 1, -1, 0.5, 3],
            [18, 21.5, 25, 28.5]
        )
    ]
)
def test_prediction(X, beta, expected):
    prediction = Prediction()
    actual = prediction.predict(X, beta)

    npt.assert_allclose(actual, expected)
    

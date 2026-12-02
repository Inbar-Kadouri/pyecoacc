import numpy as np

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeClassifierCV


class RocketInputReshaper(BaseEstimator, TransformerMixin):
    """
    Reshapes input data for the ROCKET family of transforms (sktime).
    Transforms 2D input (n_samples, 3*sequence_length) into
    3D output (n_samples, 3, sequence_length), as in CNNInputReshaper.
    """

    def __init__(self, dtype=np.float32):
        self.dtype = dtype

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = np.asarray(X)
        sequence_len = X.shape[1] // 3
        # numba (used by sktime) needs a C-contiguous array
        return np.ascontiguousarray(np.transpose(X.reshape(-1, sequence_len, 3), (0, 2, 1)), dtype=self.dtype)


def make_rocket_model(variant, random_state=42, n_jobs=1, **transform_params):
    """Generate a sklearn-compatible ROCKET-family classifier for raw ACC data.

    Pipeline: reshape -> random convolution kernels (sktime) -> StandardScaler -> RidgeClassifierCV,
    the classifier defined by the ROCKET authors (Dempster et al. 2020).
    Needs the sktime package: pip install "pyecoacc[rocket]".

    Args:
        variant (str): "rocket" (Dempster et al. 2020), "minirocket" (Dempster et al. 2021)
            or "multirocket" (Tan et al. 2022).
        random_state (int, optional): seed for the random kernels. Defaults to 42.
        n_jobs (int, optional): number of CPU cores for the transform. Defaults to 1.
        **transform_params: other settings of the sktime transform, e.g. normalise=False for "rocket".
            Unset values keep the sktime defaults, which are the values from the papers.

    Returns:
        Model (Pipeline): The ROCKET-family model wrapped in a sklearn Pipeline.
    """
    # optional dependency, imported only when used
    from sktime.transformations.panel.rocket import Rocket, MiniRocketMultivariate, MultiRocketMultivariate

    # The numba code of MultiRocket is compiled for float64; Rocket and MiniRocket use float32.
    transforms = {
        "rocket": (Rocket, np.float32),
        "minirocket": (MiniRocketMultivariate, np.float32),
        "multirocket": (MultiRocketMultivariate, np.float64),
    }
    if variant not in transforms:
        raise ValueError(f"variant must be one of {list(transforms)}, got {variant!r}")
    transform_class, dtype = transforms[variant]

    return Pipeline([
        ('reshape', RocketInputReshaper(dtype=dtype)),
        ('transform', transform_class(random_state=random_state, n_jobs=n_jobs, **transform_params)),
        # As in the authors' code and sktime's RocketClassifier: features are scaled
        # (with_mean=False replaces the authors' RidgeClassifierCV(normalize=True), removed from sklearn),
        # and the ridge strength is chosen on the training data only, from 10 values between 0.001 and 1000.
        ('scaler', StandardScaler(with_mean=False)),
        ('classifier', RidgeClassifierCV(alphas=np.logspace(-3, 3, 10))),
    ])

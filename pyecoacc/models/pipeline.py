
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer


from ..features.transform import ACCStatsTransformer


def make_classifier_pipeline(features, model, feature_scaler=False, feature_selector=False, k_selection=25,
                             impute_missing=False):
    """Make a custom classification pipeline with optional feature scaling and selection.

    Args:
        features (sklearn.Transformer): transforms the raw data into features, for example the pyecoacc ACCStatsTransformer object.
        model (sklearn.Estimator): the classification model to use. For example, an sklearn RandomForestClassifier object. 
        feature_scaler (bool, optional): If True, applies StandardScaler to the features. Defaults to False.
        feature_selector (bool, optional): if True, applies SelectKBest to the features. Defaults to False.
        k_selection (int, optional): The number of top features to select. Defaults to 25.
        impute_missing (bool, optional): If True, replaces missing (NaN) feature values with the feature's mean in the training data. Defaults to False.

    Returns:
        Model (Pipeline): A pipeline object with the specified model.
    """

    steps = [
        ('features', features),
        ('model', model)
    ]

    if feature_scaler:
        scaling_step = ('scaler', StandardScaler())
        steps.insert(1, scaling_step)

    if feature_selector:
        selection_step = ('selection', SelectKBest(score_func=f_classif, k=k_selection))
        steps.insert(1, selection_step)

    if impute_missing:
        # A window with a constant axis (e.g. a resting animal) gives 0/0 -> NaN for
        # skewness, kurtosis and the between-axis correlations. SimpleImputer (default:
        # the feature's mean in the training data) fills these in, for models that
        # cannot handle NaN (e.g. SVM, KNN, and SelectKBest).
        imputation_step = ('imputer', SimpleImputer())
        steps.insert(1, imputation_step)

    return Pipeline(steps)


def get_default_random_forest_pipeline(random_state=42):
    """
    Builds a default Random Forest classification pipeline (250 trees) with ACC stats features.

    Args:
        random_state (int, optional): seed for reproducible results. Defaults to 42.
    
    Returns:
        Model (Pipeline): A pipeline object with the default model.
    """
    model = RandomForestClassifier(n_estimators=250, max_depth=10, random_state=random_state)
    features = ACCStatsTransformer()
    return make_classifier_pipeline(features, model, feature_scaler=False, feature_selector=False)


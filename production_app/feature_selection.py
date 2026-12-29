import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif


def select_features(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    k: int = 10,
) -> list[str]:
    """Select the k highest-scoring features using ANOVA F-test."""
    if not 1 <= k <= X_train.shape[1]:
        raise ValueError("k must be between 1 and the number of features")

    selector = SelectKBest(score_func=f_classif, k=k)
    selector.fit(X_train, y_train)

    return X_train.columns[selector.get_support()].tolist()

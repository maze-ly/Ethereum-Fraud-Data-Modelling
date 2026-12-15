
from sklearn.model_selection import train_test_split


def split_data(
    data,
    target_col,
    drop_cols=None,
    test_size=0.15,
    val_size=0.15,
    random_state=42
):
    """
    Split a dataset into training, validation and testing sets.

    Parameters
    ----------
    data : pandas.DataFrame
        Dataset containing features and target.
    target_col : str
        Name of the target column.
    drop_cols : list, optional
        Columns to exclude from the features (e.g. identifiers).
    test_size : float
        Proportion of the full dataset allocated to testing.
    val_size : float
        Proportion of the full dataset allocated to validation.
    random_state : int
        Random seed for reproducibility.

    Returns
    -------
    X_train, X_val, X_test, y_train, y_val, y_test
    """

    if drop_cols is None:
        drop_cols = []

    if target_col in drop_cols:
        raise ValueError("target_col cannot also appear in drop_cols.")

    X = data.drop(columns=[target_col] + drop_cols)
    y = data[target_col]

    if not (0 < test_size < 1 and 0 < val_size < 1
            and test_size + val_size < 1):
        raise ValueError("test_size and val_size must be positive and sum to less than 1.")

    # First separate the training set from validation + testing
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=test_size + val_size,
        random_state=random_state,
        stratify=y
    )

    # Split the remaining data into validation and testing
    relative_test_size = test_size / (test_size + val_size)

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=relative_test_size,
        random_state=random_state,
        stratify=y_temp
    )

    return X_train, X_val, X_test, y_train, y_val, y_test





from sklearn.preprocessing import (
    StandardScaler,
    MinMaxScaler,
    RobustScaler
)


def scale_features(
    X_train,
    X_val,
    X_test,
    numerical_features,
    method="robust"
):
    scalers = {
        "standard": StandardScaler(),
        "minmax": MinMaxScaler(),
        "robust": RobustScaler()
    }

    if method not in scalers:
        raise ValueError(f"Unknown scaling method: {method}")

    scaler = scalers[method]

    X_train = X_train.copy()
    X_val = X_val.copy()
    X_test = X_test.copy()

    # Fit only on training data
    X_train[numerical_features] = scaler.fit_transform(
        X_train[numerical_features]
    )

    # Apply the same transformation to validation and testing
    X_val[numerical_features] = scaler.transform(
        X_val[numerical_features]
    )

    X_test[numerical_features] = scaler.transform(
        X_test[numerical_features]
    )

    return X_train, X_val, X_test, scaler

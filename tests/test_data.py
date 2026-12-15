import pandas as pd
from train import read_data, validate_data, prepare_features, split_data
from train import FEATURES
import pytest
import numpy as np


def test_read_data(sample_data, tmp_path):

    path = tmp_path / 'train.csv'
    sample_data.to_csv(path, index=False)

    loaded = read_data(
        bucket=None,
        key=None,
        local_path=path
    )

    pd.testing.assert_frame_equal(
        loaded,
        sample_data
    )

def test_validate_data(sample_data):

    validate_data(sample_data)

@pytest.mark.parametrize('price', [0, -100])
def test_invalid_price(sample_data, price):

    df = sample_data.copy()
    df.loc[0, 'price'] = price

    with pytest.raises(AssertionError, match='Некорректная цена'):
        validate_data(df)


def test_missing_price(sample_data):

    df = sample_data.copy()
    df.loc[0, 'price'] = np.nan

    with pytest.raises(AssertionError, match='Пропуски в price'):
        validate_data(df)


def test_duplicate_id(sample_data):

    df = sample_data.copy()

    df.loc[1, 'listing_id'] = df.loc[0, 'listing_id']

    with pytest.raises(AssertionError, match='Неуникальные ID'):
        validate_data(df)


def test_prepare_features(sample_data):

    X, y = prepare_features(sample_data)

    assert list(X.columns) == FEATURES
    assert X.shape == (len(sample_data), 10)
    assert len(y) == len(sample_data)

    pd.testing.assert_frame_equal(
        X, sample_data[FEATURES]
    )

    pd.testing.assert_series_equal(
        y, sample_data['price']
    )


def test_split_data(sample_data):

    X, y = prepare_features(sample_data)

    X_train, X_test, y_train, y_test = split_data(X, y)

    assert set(X_train.index).isdisjoint(X_test.index)

    assert len(X_train) + len(X_test) == len(X)

    assert X_train.index.equals(y_train.index)
    assert X_test.index.equals(y_test.index)

    assert len(X_train) > 0
    assert len(X_test) > 0

    assert len(X_test) == int(np.ceil(len(X) * 0.2))
    assert len(X_train) == len(X) - len(X_test)
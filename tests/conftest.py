import pandas as pd
import numpy as np
import pytest

from train import prepare_features, build_pipeline
from train import RANDOM_STATE


@pytest.fixture
def sample_data():

    return pd.DataFrame({
        'listing_id': pd.Series(
            ['101', '102', '103', '104', '105', '106'],
            dtype='string'
        ),
        'snapshot_date': ['2026-03-21'] * 6,
        'neighbourhood_cleansed': [
            'Camden', 'Camden', 'Camden',
            'Westminster', 'Westminster', 'Westminster'
        ],
        'property_type': [
            'Entire rental unit', 'Private room',
            'Entire rental unit', 'Entire rental unit',
            'Private room', 'Entire rental unit'
        ],
        'room_type': [
            'Entire home/apt', 'Private room',
            'Entire home/apt', 'Entire home/apt',
            'Private room', 'Entire home/apt'
        ],
        'bathrooms': [1, 1, np.nan, 2, 1, 2],
        'bedrooms': [2, 1, 2, 3, 1, np.nan],
        'beds': [2, 1, 2, 3, 1, 3],
        'accommodates': [4, 2, 4, 6, 2, 6],
        'minimum_nights': [2, 1, np.nan, 3, 1, 2],
        'latitude': [
            51.54, 51.55, 51.54, 51.50, 51.51, 51.50
        ],
        'longitude': [
            -0.14, -0.15, -0.14, -0.12, -0.13, -0.12
        ],
        'price': [200, 80, 180, 350, 100, 300]
    })

@pytest.fixture
def sample_xy(sample_data):

    return prepare_features(sample_data)

@pytest.fixture
def trained_pipeline(sample_xy):

    X, y = sample_xy

    pipeline = build_pipeline(state=RANDOM_STATE)

    pipeline.set_params(
        model__regressor__n_estimators=5
    )

    pipeline.fit(X, y)

    return pipeline
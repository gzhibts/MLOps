from pathlib import Path
import os
import pandas as pd
import numpy as np

BASE_DIR = Path(__file__).resolve().parent

FEATURES = [
    'neighbourhood_cleansed',
    'property_type',
    'room_type',
    'bathrooms',
    'bedrooms',
    'beds',
    'accommodates',
    'minimum_nights',
    'latitude',
    'longitude'
]

NUMERIC_FEATURES = [
    'bathrooms',
    'bedrooms',
    'beds',
    'accommodates',
    'minimum_nights',
    'latitude',
    'longitude'
]

CATEGORICAL_FEATURES = [
    'neighbourhood_cleansed',
    'property_type',
    'room_type'
]

MODEL_VERSION = 'airbnb-v1'

ARTIFACTS_DIR = Path(
    os.getenv('ARTIFACTS_DIR', str(BASE_DIR / 'artifacts'))
)

MODEL_PATH = ARTIFACTS_DIR / 'model.pkl'

def frame(rows):
    df = pd.DataFrame(rows, columns=FEATURES)

    df[NUMERIC_FEATURES] = df[NUMERIC_FEATURES].astype('float64')

    df[CATEGORICAL_FEATURES] = (
        df[CATEGORICAL_FEATURES]
        .astype(object)
        .replace({None: np.nan})
    )

    return df
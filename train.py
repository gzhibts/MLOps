import os
import pickle

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split, GridSearchCV, KFold

from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, mean_absolute_percentage_error

import boto3
from botocore.exceptions import BotoCoreError, ClientError
from custom_transformers import GroupImputer

from airbnb_common import BASE_DIR, ARTIFACTS_DIR, FEATURES, MODEL_PATH

LOCAL_PATH = BASE_DIR / "data" / "train.csv"
S3_BUCKET = os.getenv("S3_BUCKET")
S3_KEY = os.getenv("S3_KEY")

S3_ENDPOINT_URL = os.getenv("S3_ENDPOINT_URL")
AWS_REGION = os.getenv("AWS_DEFAULT_REGION")

RANDOM_STATE = int(os.getenv("RANDOM_STATE", "42"))
N_JOBS = int(os.getenv("N_JOBS", "-1"))

def read_s3_csv(bucket, key):

    if not bucket or not key:
        raise OSError("Не заданы параметры подключения к S3")
    
    s3 = boto3.client(
        "s3",
        endpoint_url=S3_ENDPOINT_URL,
        region_name=AWS_REGION
    )

    response = s3.get_object(
        Bucket=bucket,
        Key=key
    )

    with response["Body"] as body:
        return pd.read_csv(
            body,
            dtype={"listing_id": "string"}
        )

def read_data(bucket, key, local_path=None):

    try:
        df = read_s3_csv(bucket, key)
        print('Данные успешно загружены из S3')

    except (BotoCoreError, ClientError, OSError) as error:

        if local_path is None or not local_path.exists():
            raise

        print(
            f"{type(error).__name__}: {error}. "
            f"Переход к локальному файлу: {local_path}"
        )

        return pd.read_csv(
            local_path,
            dtype={"listing_id": "string"}
        )

    if local_path is not None:

        local_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        df.to_csv(local_path, index=False)

        print(f"Данные сохранены в {local_path}")

    return df

def validate_data(df):

    assert df['listing_id'].is_unique, 'Неуникальные ID'
    assert df['price'].notna().all(), 'Пропуски в price'
    assert (df['price'] > 0).all(), 'Некорректная цена'
    assert not df.duplicated().any(), 'Дубликаты строк'

def prepare_features(df):

    X = df[FEATURES].copy()
    y = df['price'].copy()

    return X, y

def split_data(X, y, state=RANDOM_STATE):

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        shuffle=True,
        random_state=state
    )

    assert set(X_train.index).isdisjoint(X_test.index)
    assert len(X_train) + len(X_test) == len(X)

    return X_train, X_test, y_train, y_test

def build_pipeline(state =RANDOM_STATE):

    room_imputer = GroupImputer(
        columns=['bathrooms', 'bedrooms', 'beds', 'accommodates'],
        group_by='room_type',
        strategy='median'
    )

    geo_imputer = GroupImputer(
        columns=['latitude', 'longitude'],
        group_by='neighbourhood_cleansed',
        strategy='mean'
    )

    num_cols = [
        'bathrooms',
        'bedrooms',
        'beds',
        'accommodates',
        'latitude',
        'longitude'
    ]

    cat_cols = ['neighbourhood_cleansed', 'room_type']
    rare_cat_cols = ['property_type']
    nights_cols = ['minimum_nights']

    cat_pipeline = Pipeline([
        ('imputer', SimpleImputer(
            strategy='constant',
            fill_value='Unknown'
        )),
        ('encoder', OneHotEncoder(
            handle_unknown='ignore',
            sparse_output=False
        ))
    ])

    rare_cat_pipeline = Pipeline([
        ('imputer', SimpleImputer(
            strategy='constant',
            fill_value='Unknown'
        )),
        ('encoder', OneHotEncoder(
            min_frequency=10,
            handle_unknown='infrequent_if_exist',
            sparse_output=False
        ))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('cat', cat_pipeline, cat_cols),
            ('rare_cat', rare_cat_pipeline, rare_cat_cols),
            ('nights', SimpleImputer(
                strategy='constant',
                fill_value=1
            ), nights_cols),
            ('num', 'passthrough', num_cols)
        ],
        remainder='drop'
    )

    model = TransformedTargetRegressor(
        regressor=GradientBoostingRegressor(random_state=state),
        func=np.log1p,
        inverse_func=np.expm1
    )

    pipeline = Pipeline([
        ('room_imputer', room_imputer),
        ('geo_imputer', geo_imputer),
        ('preprocessor', preprocessor),
        ('model', model)
    ])

    return pipeline

def train_model(pipeline, X_train, y_train, state=RANDOM_STATE):

    param_grid = {
        'model__regressor__n_estimators': [100, 200, 300],
        'model__regressor__max_depth': [2, 3, 5],
        'model__regressor__learning_rate': [0.05, 0.1],
        'model__regressor__min_samples_leaf': [1, 5],
        'model__regressor__loss': [
            'absolute_error',
            'squared_error',
            'huber'
        ]
    }

    cv = KFold(
        n_splits=5,
        shuffle=True,
        random_state=state
    )

    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring='neg_mean_absolute_error',
        cv=cv,
        n_jobs=N_JOBS,
        refit=True,
        return_train_score=True,
        verbose=1
    )

    grid_search.fit(X_train, y_train)

    print('Лучшие параметры:')
    print(grid_search.best_params_)

    print(f'Лучший MAE на CV: {-grid_search.best_score_:.3f}')

    return grid_search.best_estimator_

def evaluate_model(y_true, y_pred):

    return {
        'MAE': mean_absolute_error(y_true, y_pred),
        'RMSE': np.sqrt(mean_squared_error(y_true, y_pred)),
        'MAPE': mean_absolute_percentage_error(y_true, y_pred) * 100,
        'R2': r2_score(y_true, y_pred)
    }

def save_artifacts(pipeline, X_test, y_test, output_dir, model_path):

    output_dir.mkdir(parents=True, exist_ok=True)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    assert X_test.index.equals(y_test.index)

    with model_path.open('wb') as file:
        pickle.dump(pipeline, file)

    X_test.to_csv(
        output_dir / 'X_test.csv',
        index=False
    )

    y_test.to_frame('target').to_csv(
        output_dir / 'y_test.csv',
        index=False
    )

    print(f'Модель сохранена в: {model_path}')
    print(f'Тестовые данные сохранены в: {output_dir}')

def main():

    state = RANDOM_STATE

    print("Загрузка данных из S3...")

    df = read_data(
        bucket=S3_BUCKET,
        key=S3_KEY,
        local_path=LOCAL_PATH
    )

    print(f"Загружено объектов: {len(df)}")
    print(f"Количество столбцов: {df.shape[1]}")

    validate_data(df)

    X, y = prepare_features(df)

    X_train, X_test, y_train, y_test = split_data(X, y)


    print('train / test:', len(X_train), len(X_test))
    assert set(X_train.index).isdisjoint(X_test.index)
    assert len(X_train) + len(X_test) == len(X)

    pipeline = build_pipeline(state=state)

    best_pipeline = train_model(
        pipeline,
        X_train,
        y_train,
        state=state
    )


    y_pred_train = best_pipeline.predict(X_train)
    y_pred_test = best_pipeline.predict(X_test)

    results = pd.DataFrame({
        'Train': evaluate_model(y_train, y_pred_train),
        'Test': evaluate_model(y_test, y_pred_test)
    }).T

    print('Метрики модели:')
    print(results.round(3).to_string())


    save_artifacts(
    pipeline=best_pipeline,
    X_test=X_test,
    y_test=y_test,
    output_dir=ARTIFACTS_DIR,
    model_path=MODEL_PATH
)

    print('Обучение успешно завершено')


if __name__ == '__main__':
    main()

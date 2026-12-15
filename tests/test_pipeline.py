import numpy as np


def test_pipeline_transform(trained_pipeline, sample_xy):

    X, y = sample_xy

    X_transformed = trained_pipeline[:-1].transform(X)

    assert X_transformed.shape[0] == X.shape[0]

    assert X_transformed.shape[1] > 0

    assert not np.isnan(X_transformed).any()

    assert np.isfinite(X_transformed).all()

def test_pipeline_predict(trained_pipeline, sample_xy):

    X, y = sample_xy

    predictions = trained_pipeline.predict(X)

    assert predictions.shape == (len(X),)

    assert np.isfinite(predictions).all()
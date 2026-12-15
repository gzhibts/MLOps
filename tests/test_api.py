import numpy as np
from fastapi.testclient import TestClient

from app import app
from airbnb_common import MODEL_VERSION, frame


def test_predict_endpoint(trained_pipeline, sample_xy):

    X, y = sample_xy
    app.state.model = trained_pipeline

    client = TestClient(app)
    payload = X.iloc[0].to_dict()
    payload['minimum_nights'] = int(payload['minimum_nights']) # pipeline обрабатывает пропуски

    expected = trained_pipeline.predict(frame([payload]))[0]

    response = client.post('/predict', json=payload)
    assert response.status_code == 200, response.json()

    result = response.json()

    assert 'price' in result
    assert 'model_version' in result
    assert isinstance(result['price'], (int, float))
    assert np.isfinite(result['price'])
    assert result['price'] > 0
    assert result['model_version'] == MODEL_VERSION

    np.testing.assert_allclose(
        result['price'],
        expected
    )

def test_predict_invalid_input(trained_pipeline, sample_xy):

    X, y = sample_xy

    app.state.model = trained_pipeline

    client = TestClient(app)

    payload = X.iloc[0].to_dict()

    payload['bedrooms'] = 'invalid'

    response = client.post('/predict', json=payload)

    assert response.status_code == 422
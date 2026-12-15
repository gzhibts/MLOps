import pickle
import numpy as np
from train import save_artifacts

def test_pipeline_roundtrip(trained_pipeline, sample_xy, tmp_path):

    X, y = sample_xy

    predictions_before = trained_pipeline.predict(X)
    model_path = tmp_path / 'model.pkl'

    save_artifacts(
        pipeline=trained_pipeline,
        X_test=X,
        y_test=y,
        output_dir=tmp_path,
        model_path=model_path
    )

    
    assert model_path.is_file()

    with model_path.open('rb') as file:
        loaded_pipeline = pickle.load(file)


    predictions_after = loaded_pipeline.predict(X)

    np.testing.assert_array_equal(
        predictions_before,
        predictions_after
    )
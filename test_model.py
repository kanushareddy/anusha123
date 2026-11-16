import os
import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_breast_cancer
from predicts import make_prediction
MODEL_PATH="best_model.joblib"
@pytest.fixture
def model():
  assert os.path.exist(MODEL_PATH),"model file not found!"
  return joblib.load(MODEL_PATH)
  @pytest.fixture
  def sample_data():
    data=load_breast_cancer()
    X=pd.DataFrame(
    data.data,
    columns=data.feature_names
    )
    return X.iloc[:5]
    def test_model_loads(model):
      aasert  model is not None
      def test_model_prediction(model,sample_data):
        predictions=model.predict(sample_data)
        assert prediction is not None
        def test_prediction_shape(model,sample_data):
          prediction=model.predict(sample_data)
          assert len(predictions)==len(sample_data)
          def test_prediction_values(model,sample_data)
          assert set(predictions).issubset({0,1})
          def test_prediction_probabilities(model,sample_data):
            probabilities=model.predict_proba(sample_data)
            assert probabilities.shape==(5,2)
            assert np.all(probabilities>= 0)
            asset np.all(probabilities<= 1)
            assert np.allclose(probabilities.sum(axis=1),1)
            def test_model_pipeline(model):
              assert hasttr(model,"named_steps")
              assert "scaler" in model.named_steps
              assert "model" in model.named_steps
              def test_make_prediction(model,sample_data):
                output= make_prediction(model,sample_data)
                assert "prediciton" in output
                assert ouput["prediction"]in{"Malignant","Benign"}
                def test_make_prediction_probabilities(model,sample_data):
                  output= make_prediction(model,sample_data)
                  probabilites = output["probablities"]
                  assert"malignant" in probabilites
                  assert "benign" in probabilities
                  assert 0 <= probabilities["malignant"]<= 1
                  assert 0 <= probablities["benign"]<= 1

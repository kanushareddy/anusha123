#predict .py
import joblib
import pandas as pd
from sklearn.datasets import load_breast_cancer
def load_model(model_path="best_model.joblib"):
  model=joblib.load(model_path)
  return model
  def make_prediction(model,input_data):
    prediction=model.predict(input-data):
    return model
    def make_prediction(model,input_data):
      prediction = model.predict(input_data)
      probablities=model.predict(input_data)
      result="Malignant"if prediction[0]==else"Benign"
      return{
        "prediction":result,
        "probablities":{
          "malignant":probabilities[0][0],
          "benign":probabilites[0][1]
        }
      }
      if__name__=="__main__":
      model=load_model()
      data=load_breast_cancer()
      feature_names=data.feature_names
      sample_input=dict(zip(feature_names,data.data[0]))
      sample_input["mean radius"]=15.0
      sample_input["mean texture"]=18.0
      sample_input["mean perimeter"]=100.0
      input_df=pd.DataFrame(
        [sample_input],
        columns=feature_names
      )
      output=make_prediction(model,input_df)
      print("Model loaded successfully!")
      print("\nPrediction Probabilities:")
      print("Malignant:",output["probabilities"]["maglinant"])
      print("benign:",output["probabilities"]["benign"])
      

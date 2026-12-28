import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
print("DATA VALIDATION AND DIMENSIONALITY REDUCTION")
print("-"*50)
file_path="input_data.csv"
try:
  df=pd.read_csv(file_path)
  print("\nDataset loaded successfully!")
except FileNotFoundError:
  print("\nError:Dataset file not found!")
  print("Please place input_data.csv in the project folder.")
  raise SystemExit
  print("\nOriginal Dataset:")
  print(df.head())
  print("\nDataset Shape:",df.shape)
  print(df.dtypes)
  print("\nDATA VALIDATION")
  print("-"*50)
  #Check duplicate column names
  if not df.columns.is_unique:
    raise ValueError("Duplicate column names detected!")
  #Check whether all columns are numerical
  if not all(pd.api.type.is_numeric_dtype(dtype)
             for dtype in df.dtypes):
               raise TypeError("All columns must contain numerical data!")
  #Check  for missing values
  if df.isnull().values.any():
    raise ValueError("Missing value detected in the dataset!")
  #check for infinte values
  if not np.isfinite(df.to_numpy()).all():
    raise ValueError("infinte values detected in  the dataset!")
    print("Data validation sucessfully!")
    print("All column contain valid numerical data.")
    scaler=StandardScaler()
    scaled_data=scaler.fit_transform(df)
    print("\nFeature Scaling completed!")
    pca=PCA(n_components=0.95)
    reduced_data=pca.fit_transform(scaled_data)
    print("\nPCA applied successfully!")
    print("\nDIMENSIONALITY REDUCTION RESULTS")
    Print("-"*50)
    print("Original Number of Features:",df.shape[1])
    print("\nCumulative Explained Variance:")
    print(np.sum(pca.explained_variance_ratio_)
    print("\nVariance preserved:{:.2f}%".format(
      np.sum(pca.explained_variance_ratio_)*100
    ))
          columns=[
      f"Prinical_Component_{i+1}"
      for i in range(reduced_data.shape[1])
    ]
    reduced_df=pd.DataFrame(
      reduced_data,
      columns=columns
    )
    print("\nTransformed Dataset:")
    print(reduced_df.head())
    reduced_df.to_csv("pca_output.csv",index=False)
    print("\nTransformed dataset saved as pca_output.csv")
    print("\nPROGRAM EXEXCUTED SUCCESSFULLY!")
    
    

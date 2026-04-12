import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import warnings
warnings.filterwarnings("ignore")

data = pd.read_csv('Data/seattle_weather_1948-2017.csv')
print("Dataset Head: ",data.head())

print("\nDataset Info: ",data.info())
print("\nDataset Shape: ",data.shape)
print("\nMissing Values: ", data.isna().sum())


# data.dropna(inplace=True)
# print("Missing Vlaues: ", data[data.isna().any(axis=1)])
# print("Dataset Shape: ",data.shape)

# data["PRCP"].fillna(data["PRCP"].mean(), inplace=True)
data.fillna({"PRCP":data["PRCP"].mean()},inplace=True)


# from sklearn.impute import SimpleImputer
# imputer = SimpleImputer(strategy='mean',missing_values=np.nan)
# imputer = imputer.fit(data[["PRCP", "TMAX", "TMIN"]])
# imputed_data =  imputer.transform(data[["PRCP", "TMAX", "TMIN"]])
# data[["PRCP", "TMAX", "TMIN"]] = imputed_data


print("\nRain Value Counts: ", data["RAIN"].value_counts())
sns.countplot(x="RAIN", data=data)
plt.title("Distribution of RAIN")
plt.show()  
print("\nRain Mode: ", data["RAIN"].mode())
data.fillna({"RAIN":data["RAIN"].mode()[0]},inplace=True)
# data["RAIN"].fillna(data["RAIN"].mode()[0],inplace=True)


print("\nMissing Values after fill NA: ", data.isna().sum())

# X = data[["PRCP", "TMAX", "TMIN"]]
# Y = data['RAIN']



# print("Features (X): ",X.head())
# print("Target (Y): ",Y.head())

print("\nRAIN Data Type: ", data["RAIN"].dtypes)
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
data["RAIN"] = le.fit_transform(data["RAIN"])
print("\nEncoded RAIN Values: ", data["RAIN"].unique())
print("\nRAIN Data Type after Encoding: ", data["RAIN"].dtypes)


sns.histplot(data["TMAX"],kde=True)
plt.title("Distribution of TMAX")
plt.show()
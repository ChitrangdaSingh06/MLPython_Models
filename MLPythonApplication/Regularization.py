from os import X_OK
import numpy as np  
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

dataset = pd.read_csv('Data/Ecommerce Customers.csv')
print("Dataset Head: ",dataset.head())

print(dataset.describe())

fig,axis = plt.subplots(2,2,figsize=(6,5))
plt1 = sns.boxplot(x=dataset['Avg. Session Length'],ax=axis[0][0],color='skyblue')
plt2 = sns.boxplot(x=dataset['Time on App'],ax=axis[0][1],color='orange')
plt3 = sns.boxplot(x=dataset['Time on Website'],ax=axis[1][0],color='green')
plt4 = sns.boxplot(x=dataset['Length of Membership'],ax=axis[1][1],color='red')
plt.show()

#Exploratory Data Analysis (EDA)
sns.jointplot(x=dataset['Avg. Session Length'],y=dataset['Yearly Amount Spent'],color='purple')
plt.show()

print("Correlation Matrix: ",dataset.corr(numeric_only=True))

sns.jointplot(x=dataset['Length of Membership'],y=dataset['Yearly Amount Spent'],color='purple')
plt.show()

X = dataset[['Avg. Session Length', 'Time on App', 'Time on Website', 'Length of Membership']]
Y = dataset['Yearly Amount Spent']
from sklearn.model_selection import train_test_split
X_Train,X_Test,Y_Train,Y_Test = train_test_split(X,Y,test_size=0.75,random_state=101)

from sklearn.linear_model import ElasticNet, LinearRegression, ridge_regression
lm = LinearRegression()

lm.fit(X_Train,Y_Train)

print("Coefficients: ",lm.coef_)
print("Intercept: ",lm.intercept_)

predictions = lm.predict(X_Test)

from sklearn.metrics import mean_squared_error, r2_score
r2 = r2_score(Y_Test,predictions)
mean_squared_error = mean_squared_error(Y_Test,predictions)

print("R2 Score (Regression): ",r2)
#print("Mean Squared Error: ",mean_squared_error)

# plt.scatter(Y_Test,predictions,color='blue')
# plt.xlabel('Actual Values')
# plt.ylabel('Predicted Values')
# plt.title('Actual vs Predicted Values')
# plt.show()

from sklearn.linear_model import Ridge
ridge_regression = Ridge(alpha=1.0)
ridge_regression.fit(X_Train, Y_Train)

pred_ridge = ridge_regression.predict(X_Test)
r2_ridge = r2_score(Y_Test, pred_ridge)
print("R2 Score (Ridge Regression): ", r2_ridge)

from sklearn.linear_model import Lasso
lasso_regression = Lasso(alpha=0.1)
lasso_regression.fit(X_Train, Y_Train)

pred_lasso = lasso_regression.predict(X_Test)
r2_lasso = r2_score(Y_Test, pred_lasso)
print("R2 Score (Lasso Regression): ", r2_lasso)

elasticnet_regression = ElasticNet(alpha=0.1)
elasticnet_regression.fit(X_Train,Y_Train)
elasticnet_regression.predict(X_Test)





from logging import setLogRecordFactory
import numpy as np  
import pandas as pd
import matplotlib.pyplot as plt

data = pd.read_csv('Data/salary_data.csv')
print(data.head())
print(data.info())
print(data.shape)

X= data['YearsExperience'].values.reshape(-1,1)

Y = data['Salary'].values.reshape(-1,1)

# print(X)

# print(Y)

from sklearn.model_selection import train_test_split
X_train, X_test, Y_train, Y_test = train_test_split(X,Y,test_size=0.2, random_state=0)

from sklearn.linear_model import LinearRegression

slr = LinearRegression()
slr.fit(X_train,Y_train)

y_pred = slr.predict(X_test)
print(y_pred)

from sklearn.metrics import r2_score
r2 = r2_score(Y_test,y_pred)
print("R2 Score: ",r2)

plt.scatter(X_train,Y_train,color='blue')
plt.plot(X_train,slr.predict(X_train),color='red')
plt.title('Salary vs Experience (Training set)')
plt.xlabel('Years of Experience')
plt.ylabel('Salary')
plt.show()

print("Coefficients: ",slr.coef_)
print("Intercept: ",slr.intercept_)

pred_salary =  slr.predict([[5.5]])
print("Predicted Salary for 5.5 years of experience: ",pred_salary)





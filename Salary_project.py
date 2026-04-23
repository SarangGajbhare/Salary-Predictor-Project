import pandas as pd

# load dataset
data = pd.read_csv("Salary_data.csv")

# Display first 5 rows
print("Dataset Preview \n")
print(data.head())

# Show dataset info
print("\n Dataset Info \n")
print(data.info())

# Show basic statistics
print("\n Dataset Statistics \n")
print(data.describe())

x = data[['Experience']]
y = data['Salary']

# split dataset
from sklearn.model_selection import train_test_split

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

# train a model
from sklearn.linear_model import LinearRegression

model = LinearRegression()
model.fit(x_train, y_train)

print("\n Model Trained Successfully \n")

# Make Prediction
predicted_salary = model.predict([[1]])

print("\n Prediction salary for 4 years experience \n", predicted_salary[0])

import matplotlib.pyplot as plt
# Actual data points
plt.scatter(x , y, color = 'blue')
# plot regression
plt.plot(x, model.predict(x), color = 'red')
# Labels
plt.title('Salary vs Experience')
plt.xlabel("Years of experience")
plt.ylabel("Salary (LPA)")
# Show Graph
plt.show()

from sklearn.metrics import mean_absolute_error, r2_score

#prediction on test data
y_pred = model.predict(x_test)

# calculate accuracy
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n model evalution \n")
print("\n Mean Absolute Error: ", mae)
print("\n R2 Score: ", r2)
print("Growth Rate (Slope):", model.coef_[0])
print("Base Salary (Intercept):", model.intercept_)


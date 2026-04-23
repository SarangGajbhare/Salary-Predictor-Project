from flask import Flask, render_template, request
import pandas as pd
from sklearn.linear_model import LinearRegression

app = Flask(__name__)

#load dataset
data = pd.read_csv("salary_data.csv")

# input and output
x = data[["Experience"]]
y = data["Salary"]

# Train Model
model = LinearRegression()
model.fit(x, y)

#home page
@app.route("/")
def home():
    return render_template("index.html")

@app.route('/predict', methods =['POST'])
def predict():
    print(request.form)
    experience = float(request.form['experience'])

    prediction = model.predict([[experience]])

    result = round(prediction[0], 2)

    return render_template("index.html",
                           prediction_text = f"Predicted Salary: {result} LPA"
                           )
if __name__ == "__main__":
    app.run(debug = True)

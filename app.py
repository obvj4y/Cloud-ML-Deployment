from flask import Flask, request, jsonify
import joblib

app = Flask(__name__)

# Load the trained model
model = joblib.load("iris_model.pkl")

# Flower names
flowers = ["Setosa", "Versicolor", "Virginica"]

@app.route("/")
def home():
    return "Cloud-Based Machine Learning Model Deployment is Running!"

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json

    features = [[
        data["sepal_length"],
        data["sepal_width"],
        data["petal_length"],
        data["petal_width"]
    ]]

    prediction = model.predict(features)[0]

    return jsonify({
        "prediction": flowers[prediction]
    })

if __name__ == "__main__":
    app.run(debug=True)
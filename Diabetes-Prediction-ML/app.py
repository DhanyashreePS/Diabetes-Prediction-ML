from flask import Flask, render_template, request
import numpy as np
import pickle

app = Flask(__name__)

# Load trained model
model = pickle.load(open("model/diabetes_model.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    input_features = [
        float(request.form["pregnancies"]),
        float(request.form["glucose"]),
        float(request.form["bloodpressure"]),
        float(request.form["skinthickness"]),
        float(request.form["insulin"]),
        float(request.form["bmi"]),
        float(request.form["dpf"]),
        float(request.form["age"])
    ]

    features = np.array([input_features])
    prediction = model.predict(features)

    if prediction[0] == 1:
        result = "High Risk of Diabetes"
    else:
        result = "Low Risk of Diabetes"

    return render_template("result.html", prediction_text=result)

if __name__ == "__main__":
    app.run(debug=True)
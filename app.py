from flask import Flask, request, render_template, jsonify
from pymongo import MongoClient
import joblib

app = Flask(__name__)

client = MongoClient("mongodb://localhost:27017/")
db = client["spam_db"]
collection = db["messages"]

model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        text = request.form["message"]

        X = vectorizer.transform([text])
        prediction = model.predict(X)[0]
        label = "Spam" if prediction == 1 else "Ham"

        collection.insert_one({"message": text, "label": label})

        return render_template("index.html", prediction=label, message=text)

    return render_template("index.html")

@app.route("/api/predict", methods=["POST"])
def api_predict():
    data = request.json
    text = data.get("message", "")

    X = vectorizer.transform([text])
    prediction = model.predict(X)[0]
    label = "Spam" if prediction == 1 else "Ham"

    collection.insert_one({"message": text, "label": label})

    return jsonify({"message": text, "prediction": label})

if __name__ == "__main__":
    app.run(debug=True)

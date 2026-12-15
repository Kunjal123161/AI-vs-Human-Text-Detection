from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib

app = Flask(__name__)
CORS(app)

# Load trained model and TF-IDF vectorizer
model = joblib.load("ai_human_model.pkl")
tfidf = joblib.load("tfidf_vectorizer.pkl")


@app.route("/")
def home():
    return jsonify({
        "message": "AI vs Human Text Detection API is running"
    })


@app.route("/predict", methods=["POST"])
def predict():

    data = request.get_json()

    if not data or "text" not in data:
        return jsonify({
            "error": "Please provide text"
        }), 400

    text = data["text"]

    if not text.strip():
        return jsonify({
            "error": "Text cannot be empty"
        }), 400

    # Convert text into TF-IDF features
    text_tfidf = tfidf.transform([text])

    # Prediction
    prediction = model.predict(text_tfidf)[0]

    # Probability
    probabilities = model.predict_proba(text_tfidf)[0]
    confidence = max(probabilities) * 100

    if prediction == 1:
        result = "AI-generated"
    else:
        result = "Human-written"

    return jsonify({
        "prediction": result,
        "confidence": round(confidence, 2)
    })


if __name__ == "__main__":
    app.run(debug=True)
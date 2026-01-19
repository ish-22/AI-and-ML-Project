from flask import Flask, request, render_template
import joblib
import pandas as pd

# Load model and features
model = joblib.load("exam_score_model.pkl")
features = joblib.load("model_features.pkl")

app = Flask(__name__)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.form.to_dict()
    
    # Convert input to DataFrame
    input_df = pd.DataFrame([data])
    
    # Convert numeric fields
    for col in input_df.columns:
        input_df[col] = pd.to_numeric(input_df[col], errors="ignore")
    
    # One-hot encode
    input_df = pd.get_dummies(input_df)
    
    # Align with training features
    input_df = input_df.reindex(columns=features, fill_value=0)
    
    prediction = model.predict(input_df)[0]
    
    return render_template(
        "index.html",
        prediction_text=f"Predicted Exam Score: {prediction:.2f}"
    )

if __name__ == "__main__":
    app.run(debug=True)

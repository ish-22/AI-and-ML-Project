# Import Flask to create the web app, request to handle form data, and render_template to show HTML pages
from flask import Flask, request, render_template

# Import joblib to load the saved machine learning model from disk
import joblib

# Import pandas to manipulate data (creating DataFrames) before feeding it to the model
import pandas as pd

# Load the trained XGBoost model from the serialized .pkl file
model = joblib.load("exam_score_model.pkl")

# Load the exact column names/features the model was trained on so input matches perfectly
features = joblib.load("model_features.pkl")

# Initialize the Flask application
app = Flask(__name__)

# Define the route for the main homepage (URL: http://127.0.0.1:5000/)
@app.route("/")
def home():
    # When a user visits the homepage, display the index.html file
    return render_template("index.html")

# Define the route that handles the form submission when the user clicks 'Predict'
@app.route("/predict", methods=["POST"])
def predict():
    # Capture all the data the user typed into the form as a Dictionary (key-value pairs)
    data = request.form.to_dict()
    
    # Convert the dictionary into a Pandas DataFrame (a strictly formatted table), which models require
    input_df = pd.DataFrame([data])
    
    # Loop through every single column/input field in the data
    for col in input_df.columns:
        # Force the text input from the HTML form to become a real numerical value (float/integer)
        input_df[col] = pd.to_numeric(input_df[col], errors="ignore")
    
    # Automatically convert any categorical text data into binary (1s and 0s) columns for the model
    input_df = pd.get_dummies(input_df)
    
    # Crucial step: Ensure the incoming data has the exact same columns as the model was trained on. 
    # If the user's data is missing a column, fill it with 0.
    input_df = input_df.reindex(columns=features, fill_value=0)
    
    # Pass the perfectly formatted data into the XGBoost model and get the first [0] prediction result
    prediction = model.predict(input_df)[0]
    
    # Reload the index.html page, but this time pass the 'prediction_text' variable to display the score
    return render_template(
        "index.html",
        prediction_text=f"Predicted Exam Score: {prediction:.2f}"
    )

# Check if this script is being run directly (not imported by another script)
if __name__ == "__main__":
    # Start the local web server and enable debug mode for easier troubleshooting
    app.run(debug=True)

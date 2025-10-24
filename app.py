from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load the trained model
model = pickle.load(open("customer_churn_prediction.pkl", "rb"))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get values from form
        features = [float(x) for x in request.form.values()]
        final_features = [np.array(features)]
        
        # Predict
        prediction = model.predict(final_features)[0]
        output = "Customer is likely to churn ❌" if prediction == 1 else "Customer will stay ✅"

        return render_template('index.html', prediction_text=output)

    except Exception as e:
        return render_template('index.html', prediction_text=f"Error: {e}")

if __name__ == "__main__":
    app.run(debug=True)

from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import numpy as np
import os

app = Flask(__name__)
CORS(app)  
MODEL_PATH = 'iris_model.pkl'

if not os.path.exists(MODEL_PATH):
    print("ERROR: iris_model.pkl not found!")
    print("   Run Cell 10 in your Jupyter notebook first.")
    exit(1)

with open(MODEL_PATH, 'rb') as f:
    model = pickle.load(f)

print(f"Model loaded: {type(model).__name__}")


SPECIES_NAMES  = ['Iris Setosa', 'Iris Versicolor', 'Iris Virginica']
SPECIES_COLORS = ['#0F6E56',     '#185FA5',          '#533489']
SPECIES_FACTS  = [
    'Smallest petals of the three species. Very easy to classify.',
    'Medium-sized flower. Native to eastern North America.',
    'Largest petals. Found in eastern North America and Canada.'
]




@app.route('/health', methods=['GET'])
def health():
    """Check if the API is running."""
    return jsonify({
        'status': 'ok',
        'model': type(model).__name__,
        'message': 'Iris classifier API is ready!'
    })


@app.route('/predict', methods=['POST'])
def predict():
    """
    Predict iris species from measurements.

    Expects JSON body:
    {
        "sepal_length": 5.1,
        "sepal_width":  3.5,
        "petal_length": 1.4,
        "petal_width":  0.2
    }
    """
    try:
        data = request.get_json()

     
        required = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']
        for field in required:
            if field not in data:
                return jsonify({'error': f'Missing field: {field}'}), 400

    
        features = np.array([[
            float(data['sepal_length']),
            float(data['sepal_width']),
            float(data['petal_length']),
            float(data['petal_width'])
        ]])

        prediction = int(model.predict(features)[0])


        if hasattr(model, 'predict_proba'):
            probs = model.predict_proba(features)[0]
            probabilities = {
                SPECIES_NAMES[i]: round(float(p) * 100, 1)
                for i, p in enumerate(probs)
            }
            confidence = round(float(probs[prediction]) * 100, 1)
        else:
           
            probabilities = {name: 0.0 for name in SPECIES_NAMES}
            probabilities[SPECIES_NAMES[prediction]] = 100.0
            confidence = 100.0

        return jsonify({
            'species':       SPECIES_NAMES[prediction],
            'species_id':    prediction,
            'color':         SPECIES_COLORS[prediction],
            'confidence':    confidence,
            'fact':          SPECIES_FACTS[prediction],
            'probabilities': probabilities,
            'input': {
                'sepal_length': float(data['sepal_length']),
                'sepal_width':  float(data['sepal_width']),
                'petal_length': float(data['petal_length']),
                'petal_width':  float(data['petal_width'])
            }
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/info', methods=['GET'])
def info():
    """Return info about the model and dataset."""
    return jsonify({
        'algorithm':    type(model).__name__,
        'dataset':      'Iris (150 samples, 4 features, 3 classes)',
        'features':     ['sepal_length', 'sepal_width', 'petal_length', 'petal_width'],
        'species':      SPECIES_NAMES,
        'feature_ranges': {
            'sepal_length': {'min': 4.3, 'max': 7.9, 'unit': 'cm'},
            'sepal_width':  {'min': 2.0, 'max': 4.4, 'unit': 'cm'},
            'petal_length': {'min': 1.0, 'max': 6.9, 'unit': 'cm'},
            'petal_width':  {'min': 0.1, 'max': 2.5, 'unit': 'cm'}
        }
    })



if __name__ == '__main__':
    print()
    print("=" * 45)
    print("  Iris Classifier API")
    print("  http://localhost:5000")
    print("=" * 45)
    print("  GET  /health   -> check server is running")
    print("  POST /predict  -> get a prediction")
    print("  GET  /info     -> model information")
    print("=" * 45)
    print()
    app.run(debug=True, port=5000)
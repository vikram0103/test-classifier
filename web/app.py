from flask import Flask, render_template, request, jsonify
import joblib
import os
import sys

# Add parent directory to path to import text_preprocessing
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from text_preprocessing import preprocess_text

app = Flask(__name__)

# Load model and vectorizer
MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'model', 'saved_model.pkl')
VECTORIZER_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'model', 'vectorizer.pkl')
METADATA_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'model', 'metadata.pkl')

print("Loading model and vectorizer...")
model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VECTORIZER_PATH)
metadata = joblib.load(METADATA_PATH)
print(f"Model loaded: {metadata['best_model']}")
print(f"Categories: {metadata['categories']}")

@app.route('/')
def home():
    """Render the home page"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """
    Predict the category of input text
    """
    try:
        # Get input text from request
        data = request.get_json()
        text = data.get('text', '')
        
        if not text or text.strip() == '':
            return jsonify({
                'error': 'Please enter some text to classify'
            }), 400
        
        # Preprocess the text
        cleaned_text = preprocess_text(text)
        
        if not cleaned_text or cleaned_text.strip() == '':
            return jsonify({
                'error': 'Text is too short or contains no meaningful words'
            }), 400
        
        # Vectorize
        text_vectorized = vectorizer.transform([cleaned_text])
        
        # Predict
        prediction = model.predict(text_vectorized)[0]
        
        # Get probability scores if available
        if hasattr(model, 'predict_proba'):
            probabilities = model.predict_proba(text_vectorized)[0]
            confidence = float(max(probabilities)) * 100
            
            # Get all category probabilities
            category_scores = {}
            for cat, prob in zip(metadata['categories'], probabilities):
                category_scores[cat] = float(prob) * 100
        else:
            confidence = 100.0  # If model doesn't support probabilities
            category_scores = {prediction: 100.0}
        
        return jsonify({
            'prediction': prediction.capitalize(),
            'confidence': round(confidence, 2),
            'category_scores': category_scores,
            'original_text': text,
            'cleaned_text': cleaned_text
        })
    
    except Exception as e:
        return jsonify({
            'error': f'An error occurred: {str(e)}'
        }), 500

@app.route('/health')
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model': metadata['best_model'],
        'accuracy': metadata['accuracy']
    })

if __name__ == '__main__':
    print("\n" + "="*60)
    print("NEWS CATEGORY CLASSIFIER - WEB APP")
    print("="*60)
    print(f"Model: {metadata['best_model']}")
    print(f"Accuracy: {metadata['accuracy']:.4f}")
    print(f"Categories: {', '.join(metadata['categories'])}")
    print("="*60)
    print("\nStarting Flask server...")
    print("Open http://localhost:5000 in your browser")
    print("="*60 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)

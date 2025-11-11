import joblib
from text_preprocessing import preprocess_text

print("=" * 60)
print("MODEL TESTING SCRIPT")
print("=" * 60)

# Load model, vectorizer, and metadata
print("\nLoading model and vectorizer...")
model = joblib.load('model/saved_model.pkl')
vectorizer = joblib.load('model/vectorizer.pkl')
metadata = joblib.load('model/metadata.pkl')

print(f"Model: {metadata['best_model']}")
print(f"Accuracy: {metadata['accuracy']:.4f}")
print(f"Categories: {', '.join(metadata['categories'])}")

# Test samples
test_samples = [
    {
        "text": "The Lakers won the NBA championship defeating the Warriors with a final score of 108-95",
        "expected": "sports"
    },
    {
        "text": "The President announced new economic policies to boost infrastructure and create jobs",
        "expected": "politics"
    },
    {
        "text": "Apple launched new iPhone with revolutionary AI capabilities and 5G technology",
        "expected": "technology"
    },
    {
        "text": "The movie broke all box office records this weekend earning over 200 million dollars",
        "expected": "entertainment"
    },
    {
        "text": "Company stocks soared today as quarterly earnings exceeded analyst expectations by 25 percent",
        "expected": "business"
    },
    {
        "text": "New research shows that regular exercise significantly reduces the risk of heart disease",
        "expected": "health"
    }
]

print("\n" + "=" * 60)
print("TESTING PREDICTIONS")
print("=" * 60)

correct = 0
for i, sample in enumerate(test_samples, 1):
    text = sample['text']
    expected = sample['expected']
    
    # Preprocess and predict
    cleaned = preprocess_text(text)
    vectorized = vectorizer.transform([cleaned])
    prediction = model.predict(vectorized)[0]
    
    # Get confidence if available
    if hasattr(model, 'predict_proba'):
        probabilities = model.predict_proba(vectorized)[0]
        confidence = max(probabilities) * 100
    else:
        confidence = 100.0
    
    # Check if correct
    is_correct = prediction.lower() == expected.lower()
    if is_correct:
        correct += 1
    
    status = "✓" if is_correct else "✗"
    
    print(f"\n{i}. {status} Text: {text[:70]}...")
    print(f"   Expected: {expected.capitalize()}")
    print(f"   Predicted: {prediction.capitalize()} (Confidence: {confidence:.1f}%)")

print("\n" + "=" * 60)
print(f"ACCURACY: {correct}/{len(test_samples)} ({correct/len(test_samples)*100:.1f}%)")
print("=" * 60)

# Interactive testing
print("\n" + "=" * 60)
print("INTERACTIVE TESTING")
print("=" * 60)
print("Enter your own text to classify (or 'quit' to exit)")

while True:
    print("\nEnter text: ", end='')
    user_text = input().strip()
    
    if user_text.lower() in ['quit', 'exit', 'q']:
        print("Exiting...")
        break
    
    if not user_text:
        print("Please enter some text!")
        continue
    
    try:
        # Preprocess and predict
        cleaned = preprocess_text(user_text)
        
        if not cleaned.strip():
            print("Text too short or no meaningful words found!")
            continue
        
        vectorized = vectorizer.transform([cleaned])
        prediction = model.predict(vectorized)[0]
        
        # Get confidence and all probabilities
        if hasattr(model, 'predict_proba'):
            probabilities = model.predict_proba(vectorized)[0]
            confidence = max(probabilities) * 100
            
            print(f"\nPrediction: {prediction.capitalize()}")
            print(f"Confidence: {confidence:.1f}%")
            print("\nAll category probabilities:")
            for cat, prob in zip(metadata['categories'], probabilities):
                bar_length = int(prob * 30)
                bar = '█' * bar_length
                print(f"  {cat.capitalize():15} {bar:30} {prob*100:5.1f}%")
        else:
            print(f"\nPrediction: {prediction.capitalize()}")
            
    except Exception as e:
        print(f"Error: {str(e)}")

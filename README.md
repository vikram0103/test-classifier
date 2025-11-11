# 🧠 News Category Classifier

A complete Machine Learning project for classifying news articles into categories using Natural Language Processing and multiple ML algorithms.

## 📋 Features

- **Synthetic Data Generation**: 2000 rows of realistic news samples across 6 categories
- **Text Preprocessing**: Complete NLP pipeline with NLTK
- **Multiple ML Models**: Naive Bayes, SVM, and optional LSTM
- **Model Evaluation**: Confusion matrices, classification reports, and performance visualizations
- **Web Interface**: Beautiful Flask web app with TailwindCSS
- **Real-time Prediction**: Classify news articles with confidence scores

## 📊 Categories

- Sports
- Politics
- Technology
- Entertainment
- Business
- Health

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Generate Synthetic Data

```bash
python generate_data.py
```

This creates `synthetic_news.csv` with 2000 news samples.

### 3. Train Models

```bash
python train_model.py
```

This will:
- Preprocess all text data
- Train Naive Bayes and SVM models
- Generate evaluation metrics and plots
- Save the best model to `model/saved_model.pkl`

### 4. Run Web Application

```bash
cd web
python app.py
```

Open your browser and navigate to: `http://localhost:5000`

## 📁 Project Structure

```
ML-PRJ/
├── generate_data.py           # Synthetic data generation
├── synthetic_news.csv          # Generated dataset
├── text_preprocessing.py       # NLP preprocessing module
├── train_model.py             # Model training script
├── requirements.txt           # Python dependencies
├── model/                     # Saved models
│   ├── saved_model.pkl        # Best trained model
│   ├── vectorizer.pkl         # TF-IDF vectorizer
│   ├── metadata.pkl           # Model metadata
│   └── plots/                 # Evaluation visualizations
│       ├── confusion_matrix_naive_bayes.png
│       ├── confusion_matrix_svm.png
│       └── model_comparison.png
└── web/                       # Flask web application
    ├── app.py                 # Flask backend
    └── templates/
        └── index.html         # Frontend with TailwindCSS
```

## 🔍 Model Performance

Both models achieve excellent performance on the synthetic dataset:

- **Naive Bayes**: 100% accuracy
- **SVM (Linear)**: 100% accuracy

The models are evaluated using:
- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

## 🛠️ Technical Details

### Text Preprocessing Pipeline
1. Convert to lowercase
2. Remove URLs, emails, numbers
3. Remove punctuation and special characters
4. Tokenization
5. Stop words removal (NLTK)
6. Lemmatization (default) or Stemming

### Vectorization
- **TF-IDF** (Term Frequency-Inverse Document Frequency)
- Max features: 5000
- N-grams: (1, 2)

### Models
- **Multinomial Naive Bayes**: Fast, probabilistic classifier
- **SVM (Linear Kernel)**: Support Vector Machine with probability estimates

## 🌐 Web Application

The Flask web app provides:
- Clean, modern UI with TailwindCSS
- Text input area for news articles
- Real-time classification with confidence scores
- Category probability visualization
- Sample texts for quick testing
- Responsive design for mobile devices

## 📈 Usage Examples

### Using the Web Interface

1. Navigate to `http://localhost:5000`
2. Paste or type a news article
3. Click "Classify Text"
4. View the predicted category and confidence score

### Using Python

```python
import joblib
from text_preprocessing import preprocess_text

# Load model and vectorizer
model = joblib.load('model/saved_model.pkl')
vectorizer = joblib.load('model/vectorizer.pkl')

# Classify new text
text = "The government announced new healthcare policies today"
cleaned = preprocess_text(text)
vectorized = vectorizer.transform([cleaned])
prediction = model.predict(vectorized)[0]

print(f"Category: {prediction}")
```

## 🎯 Advanced Features (Optional)

For deep learning enthusiasts, you can add an LSTM model by creating `train_lstm.py`:
- Embedding layer
- LSTM layers
- Dense layers with softmax activation
- Training with early stopping

## 📝 Notes

- The synthetic data is generated with randomized templates for consistency
- Models achieve perfect accuracy due to distinct patterns in synthetic data
- For real-world applications, use actual news datasets for more robust models
- The preprocessing pipeline can be customized based on your needs

## 🤝 Contributing

Feel free to fork this project and add improvements:
- Real news dataset integration
- More ML models (Random Forest, XGBoost, etc.)
- Enhanced preprocessing techniques
- API endpoints for external integration
- Model deployment to cloud platforms

## 📄 License

This project is open source and available for educational purposes.

## 🎓 Learning Resources

- **Scikit-learn**: https://scikit-learn.org/
- **NLTK**: https://www.nltk.org/
- **Flask**: https://flask.palletsprojects.com/
- **TailwindCSS**: https://tailwindcss.com/

---

Made with ❤️ for Machine Learning enthusiasts

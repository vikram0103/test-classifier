# 🚀 Quick Start Guide

## Project Structure
```
ML-PRJ/
├── 📄 generate_data.py          # Generate 2000 synthetic news samples
├── 📄 synthetic_news.csv         # Generated dataset
├── 📄 text_preprocessing.py      # NLP preprocessing pipeline
├── 📄 train_model.py            # Train Naive Bayes & SVM
├── 📄 train_lstm.py             # Train LSTM (Optional)
├── 📄 test_model.py             # Test predictions
├── 📄 setup_and_run.py          # Interactive setup script
├── 📄 requirements.txt          # Dependencies
├── 📁 model/                    # Saved models & plots
│   ├── saved_model.pkl
│   ├── vectorizer.pkl
│   ├── metadata.pkl
│   └── plots/
│       ├── confusion_matrix_naive_bayes.png
│       ├── confusion_matrix_svm.png
│       └── model_comparison.png
└── 📁 web/                      # Flask application
    ├── app.py
    └── templates/
        └── index.html
```

## 🎯 What You Have

✅ **Synthetic Dataset**: 2000 news articles across 6 categories
✅ **Text Preprocessing**: Complete NLP pipeline with NLTK
✅ **TF-IDF Vectorization**: Convert text to numerical features
✅ **ML Models**: Naive Bayes (100% accuracy) & SVM (100% accuracy)
✅ **Model Evaluation**: Confusion matrices and performance plots
✅ **Flask Web App**: Beautiful UI with TailwindCSS
✅ **Optional LSTM**: Deep learning implementation ready

## ⚡ Quick Commands

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Everything (Automated)
```bash
python setup_and_run.py
# Choose option 7 for complete setup
```

### 3. Manual Setup
```bash
# Generate data
python generate_data.py

# Train models
python train_model.py

# Test predictions
python test_model.py

# Start web app
cd web
python app.py
```

### 4. Train LSTM (Optional)
```bash
python train_lstm.py
```

## 🌐 Using the Web App

1. **Start Server**:
   ```bash
   cd web
   python app.py
   ```

2. **Open Browser**: Navigate to `http://localhost:5000`

3. **Classify Text**:
   - Paste news article
   - Click "Classify Text"
   - View prediction with confidence score

## 📊 Model Performance

**Naive Bayes**: 100% accuracy (Selected as best model)
**SVM**: 100% accuracy

Both models achieve perfect classification on the synthetic dataset.

## 🎨 Features

### Web Interface
- Modern UI with TailwindCSS
- Real-time predictions
- Confidence scores
- Category probabilities visualization
- Sample texts for quick testing
- Responsive design

### Machine Learning
- TF-IDF vectorization (5000 features, bigrams)
- Multinomial Naive Bayes classifier
- Linear SVM with probability estimates
- Complete preprocessing pipeline
- Model persistence with joblib

## 📝 Categories

1. **Sports** - Team victories, championships, player achievements
2. **Politics** - Government policies, elections, legislation
3. **Technology** - New products, AI, software updates
4. **Entertainment** - Movies, music, TV shows, celebrities
5. **Business** - Stock market, earnings, mergers, trade
6. **Health** - Medical research, treatments, wellness

## 🧪 Testing

Run the test script to verify model predictions:

```bash
python test_model.py
```

This will:
- Test 6 sample predictions
- Show accuracy and confidence
- Allow interactive testing

## 📈 View Results

All visualizations are saved in `model/plots/`:
- Confusion matrices for each model
- Model performance comparison chart

## 🔧 Troubleshooting

**Issue**: NLTK data not found
**Solution**: The script will auto-download required data

**Issue**: Port 5000 already in use
**Solution**: Change port in `web/app.py`: `app.run(port=5001)`

**Issue**: Model not found
**Solution**: Run `python train_model.py` first

## 💡 Next Steps

1. **Try the web interface** - Test with your own text
2. **Examine the plots** - Check confusion matrices
3. **Train LSTM** - For deep learning comparison
4. **Customize** - Modify categories or add more data
5. **Deploy** - Use gunicorn for production

## 🎓 Learning Points

- Text preprocessing with NLTK
- TF-IDF vectorization
- Naive Bayes for text classification
- SVM with probability estimates
- Model evaluation and visualization
- Flask web development
- Modern frontend with TailwindCSS

## 📞 API Endpoints

The Flask app provides:

- `GET /` - Home page
- `POST /predict` - Classify text
  ```json
  {
    "text": "Your news article here"
  }
  ```
- `GET /health` - Health check

## 🎉 Success!

Your complete News Category Classifier is ready to use!

Try it now at: **http://localhost:5000**

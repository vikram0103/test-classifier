import pandas as pd
import numpy as np
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.metrics import precision_score, recall_score, f1_score
import matplotlib.pyplot as plt
import seaborn as sns
from text_preprocessing import batch_preprocess

# Create directories for saving models and plots
os.makedirs('model', exist_ok=True)
os.makedirs('model/plots', exist_ok=True)

print("=" * 60)
print("NEWS CATEGORY CLASSIFICATION - MODEL TRAINING")
print("=" * 60)

# Load data
print("\n[1/7] Loading dataset...")
df = pd.read_csv('synthetic_news.csv')
print(f"   Loaded {len(df)} samples")
print(f"   Categories: {df['category'].unique().tolist()}")
print(f"\n   Distribution:")
print(df['category'].value_counts())

# Preprocess text
print("\n[2/7] Preprocessing text data...")
df['cleaned_text'] = batch_preprocess(df['text'].tolist())
print("   Preprocessing complete")

# Check for any empty texts after preprocessing
df = df[df['cleaned_text'].str.strip().astype(bool)]
print(f"   Samples after removing empty texts: {len(df)}")

# Split data
print("\n[3/7] Splitting data (80% train, 20% test)...")
X_train, X_test, y_train, y_test = train_test_split(
    df['cleaned_text'], 
    df['category'], 
    test_size=0.2, 
    random_state=42,
    stratify=df['category']
)
print(f"   Training samples: {len(X_train)}")
print(f"   Testing samples: {len(X_test)}")

# Vectorization with TF-IDF
print("\n[4/7] Vectorizing text with TF-IDF...")
vectorizer = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.8
)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)
print(f"   TF-IDF features: {X_train_tfidf.shape[1]}")

# Save vectorizer
joblib.dump(vectorizer, 'model/vectorizer.pkl')
print("   Saved vectorizer to 'model/vectorizer.pkl'")

# Train models
print("\n[5/7] Training models...")
models = {
    'Naive Bayes': MultinomialNB(),
    'SVM': SVC(kernel='linear', probability=True, random_state=42)
}

results = {}

for name, model in models.items():
    print(f"\n   Training {name}...")
    model.fit(X_train_tfidf, y_train)
    
    # Predictions
    y_pred = model.predict(X_test_tfidf)
    
    # Metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted')
    recall = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')
    
    results[name] = {
        'model': model,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'y_pred': y_pred
    }
    
    print(f"   {name} - Accuracy: {accuracy:.4f}, F1-Score: {f1:.4f}")

# Model Evaluation
print("\n[6/7] Evaluating models...")
print("\n" + "=" * 60)
print("CLASSIFICATION REPORTS")
print("=" * 60)

for name, result in results.items():
    print(f"\n{name}:")
    print("-" * 60)
    print(classification_report(y_test, result['y_pred']))

# Find best model
best_model_name = max(results, key=lambda x: results[x]['f1'])
best_model = results[best_model_name]['model']
best_accuracy = results[best_model_name]['accuracy']
best_f1 = results[best_model_name]['f1']

print("\n" + "=" * 60)
print(f"BEST MODEL: {best_model_name}")
print(f"Accuracy: {best_accuracy:.4f}")
print(f"F1-Score: {best_f1:.4f}")
print("=" * 60)

# Save best model
joblib.dump(best_model, 'model/saved_model.pkl')
print(f"\nSaved best model ({best_model_name}) to 'model/saved_model.pkl'")

# Generate confusion matrices
print("\n[7/7] Generating visualizations...")

for name, result in results.items():
    plt.figure(figsize=(10, 8))
    cm = confusion_matrix(y_test, result['y_pred'])
    
    sns.heatmap(
        cm, 
        annot=True, 
        fmt='d', 
        cmap='Blues',
        xticklabels=sorted(df['category'].unique()),
        yticklabels=sorted(df['category'].unique())
    )
    
    plt.title(f'Confusion Matrix - {name}\nAccuracy: {result["accuracy"]:.4f}, F1-Score: {result["f1"]:.4f}')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    
    filename = f"model/plots/confusion_matrix_{name.replace(' ', '_').lower()}.png"
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"   Saved: {filename}")
    plt.close()

# Model comparison chart
plt.figure(figsize=(12, 6))
metrics = ['accuracy', 'precision', 'recall', 'f1']
x = np.arange(len(metrics))
width = 0.35

for i, (name, result) in enumerate(results.items()):
    values = [result[metric] for metric in metrics]
    plt.bar(x + i * width, values, width, label=name, alpha=0.8)

plt.xlabel('Metrics')
plt.ylabel('Score')
plt.title('Model Performance Comparison')
plt.xticks(x + width / 2, ['Accuracy', 'Precision', 'Recall', 'F1-Score'])
plt.ylim(0, 1.1)
plt.legend()
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()

plt.savefig('model/plots/model_comparison.png', dpi=300, bbox_inches='tight')
print(f"   Saved: model/plots/model_comparison.png")
plt.close()

# Find and display misclassified examples
print("\n" + "=" * 60)
print("TOP MISCLASSIFIED EXAMPLES")
print("=" * 60)

best_y_pred = results[best_model_name]['y_pred']
misclassified_mask = y_test != best_y_pred
misclassified_indices = y_test[misclassified_mask].index

if len(misclassified_indices) > 0:
    print(f"\nTotal misclassified: {len(misclassified_indices)}")
    print(f"\nShowing first 5 examples:\n")
    
    for i, idx in enumerate(misclassified_indices[:5], 1):
        original_text = df.loc[idx, 'text']
        true_label = y_test.loc[idx]
        pred_label = best_y_pred[list(y_test.index).index(idx)]
        
        print(f"{i}. Text: {original_text[:80]}...")
        print(f"   True: {true_label} | Predicted: {pred_label}\n")
else:
    print("\nNo misclassifications found!")

# Save metadata
metadata = {
    'best_model': best_model_name,
    'accuracy': best_accuracy,
    'f1_score': best_f1,
    'categories': sorted(df['category'].unique().tolist()),
    'total_samples': len(df),
    'train_samples': len(X_train),
    'test_samples': len(X_test)
}
joblib.dump(metadata, 'model/metadata.pkl')

print("\n" + "=" * 60)
print("TRAINING COMPLETE!")
print("=" * 60)
print(f"\nModel files saved in 'model/' directory:")
print("  - saved_model.pkl (best model)")
print("  - vectorizer.pkl")
print("  - metadata.pkl")
print(f"\nPlots saved in 'model/plots/' directory")

import pandas as pd
import numpy as np
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout, Bidirectional
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.utils import to_categorical
import matplotlib.pyplot as plt
from text_preprocessing import batch_preprocess

# Create directories
os.makedirs('model/lstm', exist_ok=True)

print("=" * 60)
print("LSTM MODEL TRAINING FOR NEWS CLASSIFICATION")
print("=" * 60)

# Load and preprocess data
print("\n[1/6] Loading and preprocessing data...")
df = pd.read_json("C:\Users\vikra\Downloads\archive (1)\News_Category_Dataset_v3.json")
df['cleaned_text'] = batch_preprocess(df['text'].tolist())
df = df[df['cleaned_text'].str.strip().astype(bool)]
print(f"   Total samples: {len(df)}")

# Encode labels
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(df['category'])
y_categorical = to_categorical(y_encoded)
num_classes = len(label_encoder.classes_)

print(f"   Categories: {label_encoder.classes_.tolist()}")
print(f"   Number of classes: {num_classes}")

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    df['cleaned_text'], 
    y_categorical,
    test_size=0.2, 
    random_state=42,
    stratify=y_encoded
)

# Tokenization
print("\n[2/6] Tokenizing text...")
max_words = 5000
max_len = 100

tokenizer = Tokenizer(num_words=max_words, oov_token='<OOV>')
tokenizer.fit_on_texts(X_train)

X_train_seq = tokenizer.texts_to_sequences(X_train)
X_test_seq = tokenizer.texts_to_sequences(X_test)

X_train_pad = pad_sequences(X_train_seq, maxlen=max_len, padding='post', truncating='post')
X_test_pad = pad_sequences(X_test_seq, maxlen=max_len, padding='post', truncating='post')

print(f"   Vocabulary size: {len(tokenizer.word_index)}")
print(f"   Sequence length: {max_len}")
print(f"   Training sequences: {X_train_pad.shape}")
print(f"   Testing sequences: {X_test_pad.shape}")

# Build LSTM model
print("\n[3/6] Building LSTM model...")
model = Sequential([
    # Embedding layer
    Embedding(input_dim=max_words, output_dim=128, input_length=max_len),
    
    # Bidirectional LSTM layers
    Bidirectional(LSTM(64, return_sequences=True)),
    Dropout(0.5),
    
    Bidirectional(LSTM(32)),
    Dropout(0.5),
    
    # Dense layers
    Dense(64, activation='relu'),
    Dropout(0.5),
    
    Dense(num_classes, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("\nModel Architecture:")
model.summary()

# Callbacks
callbacks = [
    EarlyStopping(
        monitor='val_loss',
        patience=5,
        restore_best_weights=True,
        verbose=1
    ),
    ModelCheckpoint(
        'model/lstm/best_lstm_model.h5',
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    )
]

# Train model
print("\n[4/6] Training LSTM model...")
history = model.fit(
    X_train_pad, 
    y_train,
    validation_data=(X_test_pad, y_test),
    epochs=50,
    batch_size=32,
    callbacks=callbacks,
    verbose=1
)

# Evaluate model
print("\n[5/6] Evaluating model...")
test_loss, test_accuracy = model.evaluate(X_test_pad, y_test, verbose=0)
print(f"\nTest Accuracy: {test_accuracy:.4f}")
print(f"Test Loss: {test_loss:.4f}")

# Predictions
y_pred_probs = model.predict(X_test_pad)
y_pred = np.argmax(y_pred_probs, axis=1)
y_true = np.argmax(y_test, axis=1)

# Classification report
from sklearn.metrics import classification_report, confusion_matrix
print("\nClassification Report:")
print(classification_report(
    y_true, 
    y_pred, 
    target_names=label_encoder.classes_
))

# Plot training history
print("\n[6/6] Generating plots...")
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Accuracy plot
axes[0].plot(history.history['accuracy'], label='Training Accuracy', linewidth=2)
axes[0].plot(history.history['val_accuracy'], label='Validation Accuracy', linewidth=2)
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Accuracy')
axes[0].set_title('LSTM Model Accuracy')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Loss plot
axes[1].plot(history.history['loss'], label='Training Loss', linewidth=2)
axes[1].plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Loss')
axes[1].set_title('LSTM Model Loss')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('model/lstm/training_history.png', dpi=300, bbox_inches='tight')
print("   Saved: model/lstm/training_history.png")
plt.close()

# Confusion matrix
plt.figure(figsize=(10, 8))
cm = confusion_matrix(y_true, y_pred)
import seaborn as sns
sns.heatmap(
    cm, 
    annot=True, 
    fmt='d', 
    cmap='Blues',
    xticklabels=label_encoder.classes_,
    yticklabels=label_encoder.classes_
)
plt.title(f'LSTM Confusion Matrix\nAccuracy: {test_accuracy:.4f}')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.tight_layout()
plt.savefig('model/lstm/confusion_matrix_lstm.png', dpi=300, bbox_inches='tight')
print("   Saved: model/lstm/confusion_matrix_lstm.png")
plt.close()

# Save tokenizer and label encoder
joblib.dump(tokenizer, 'model/lstm/tokenizer.pkl')
joblib.dump(label_encoder, 'model/lstm/label_encoder.pkl')

# Save metadata
lstm_metadata = {
    'model_type': 'LSTM',
    'accuracy': float(test_accuracy),
    'categories': label_encoder.classes_.tolist(),
    'max_words': max_words,
    'max_len': max_len,
    'vocabulary_size': len(tokenizer.word_index)
}
joblib.dump(lstm_metadata, 'model/lstm/lstm_metadata.pkl')

print("\n" + "=" * 60)
print("LSTM TRAINING COMPLETE!")
print("=" * 60)
print(f"\nModel accuracy: {test_accuracy:.4f}")
print(f"\nSaved files:")
print("  - model/lstm/best_lstm_model.h5")
print("  - model/lstm/tokenizer.pkl")
print("  - model/lstm/label_encoder.pkl")
print("  - model/lstm/lstm_metadata.pkl")
print("  - model/lstm/training_history.png")
print("  - model/lstm/confusion_matrix_lstm.png")

print("\n" + "=" * 60)
print("To use this model in the Flask app, update app.py to load LSTM model")
print("=" * 60)

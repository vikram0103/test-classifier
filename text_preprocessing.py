import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer, WordNetLemmatizer

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet', quiet=True)

try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab', quiet=True)

# Initialize preprocessing tools
stop_words = set(stopwords.words('english'))
stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()


def preprocess_text(text, use_stemming=False, use_lemmatization=True):
    """
    Preprocess text data for NLP tasks.
    
    Parameters:
    -----------
    text : str
        Input text to preprocess
    use_stemming : bool
        Apply stemming if True
    use_lemmatization : bool
        Apply lemmatization if True (default)
    
    Returns:
    --------
    str
        Cleaned and preprocessed text
    """
    # Convert to lowercase
    text = text.lower()
    
    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    
    # Remove email addresses
    text = re.sub(r'\S+@\S+', '', text)
    
    # Remove numbers
    text = re.sub(r'\d+', '', text)
    
    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Tokenize
    tokens = word_tokenize(text)
    
    # Remove stop words
    tokens = [token for token in tokens if token not in stop_words]
    
    # Apply stemming or lemmatization
    if use_stemming:
        tokens = [stemmer.stem(token) for token in tokens]
    elif use_lemmatization:
        tokens = [lemmatizer.lemmatize(token) for token in tokens]
    
    # Join tokens back into string
    cleaned_text = ' '.join(tokens)
    
    return cleaned_text


def batch_preprocess(texts, use_stemming=False, use_lemmatization=True):
    """
    Preprocess a list of texts.
    
    Parameters:
    -----------
    texts : list
        List of text strings to preprocess
    use_stemming : bool
        Apply stemming if True
    use_lemmatization : bool
        Apply lemmatization if True (default)
    
    Returns:
    --------
    list
        List of cleaned and preprocessed texts
    """
    return [preprocess_text(text, use_stemming, use_lemmatization) for text in texts]


# Test function
if __name__ == "__main__":
    # Test the preprocessing
    sample_texts = [
        "The government passed a new bill today!",
        "Team won the championship 5-3.",
        "New iPhone 15 launched with AI features @ $999"
    ]
    
    print("Original texts:")
    for text in sample_texts:
        print(f"  - {text}")
    
    print("\nPreprocessed texts:")
    for text in sample_texts:
        cleaned = preprocess_text(text)
        print(f"  - {cleaned}")

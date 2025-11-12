import pandas as pd
import numpy as np
from gensim.models import Word2Vec
from nltk.tokenize import word_tokenize
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib
import nltk
nltk.download('punkt')

# Load dataset
df = pd.read_csv("twitter_data.csv")

# Tokenize tweets
df['tokens'] = df['tweet'].apply(lambda x: word_tokenize(str(x).lower()))

# Train Word2Vec model
w2v_model = Word2Vec(sentences=df['tokens'], vector_size=100, window=5, min_count=1, workers=4)
w2v_model.save("word2vec.model")

# Convert each tweet into a vector (mean of word embeddings)
def get_vector(tokens):
    vectors = [w2v_model.wv[word] for word in tokens if word in w2v_model.wv]
    return np.mean(vectors, axis=0) if len(vectors) > 0 else np.zeros(100)

X = np.array([get_vector(tokens) for tokens in df['tokens']])
y = df['sentiment']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Logistic Regression model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Evaluate model
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", round(accuracy, 2))

# Save model
joblib.dump(model, "model.pkl")
print("Model and Word2Vec saved successfully!")

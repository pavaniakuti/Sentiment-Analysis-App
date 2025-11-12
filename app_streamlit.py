import streamlit as st
import joblib
import numpy as np
from nltk.tokenize import word_tokenize
from gensim.models import Word2Vec

# Load model and word2vec
model = joblib.load("model.pkl")
w2v_model = Word2Vec.load("word2vec.model")

# Title
st.title("Twitter Sentiment Analysis 🐦")
st.write("Predicts whether a tweet is Positive or Negative using Word2Vec + Logistic Regression.")

# Input text
tweet = st.text_area("Enter a tweet:")

# Predict
if st.button("Analyze Sentiment"):
    if tweet.strip():
        tokens = word_tokenize(tweet.lower())
        # Create average word vector
        valid_tokens = [w for w in tokens if w in w2v_model.wv]
        if valid_tokens:
            avg_vec = np.mean([w2v_model.wv[w] for w in valid_tokens], axis=0).reshape(1, -1)
            prediction = model.predict(avg_vec)[0]
            if prediction == 'positive':
                st.success("✅ Sentiment: Positive")
            else:
                st.error("❌ Sentiment: Negative")
        else:
            st.warning("No known words found in the tweet.")
    else:
        st.warning("Please enter a tweet.")

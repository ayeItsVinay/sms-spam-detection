import streamlit as st
import pickle
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

# Download NLTK resources once
@st.cache_resource
def download_nltk_resources():
    nltk.download("punkt_tab", quiet=True)
    nltk.download("stopwords", quiet=True)

download_nltk_resources()

ps = PorterStemmer()

def transform_text(text):
    text = text.lower()
    text = nltk.word_tokenize(text)

    y = []
    for i in text:
        if i.isalnum():
            y.append(i)

    text.clear()

    for i in y:
        if i not in stopwords.words('english') and i not in string.punctuation:
            text.append(ps.stem(i))

    return " ".join(text)

tfidf = pickle.load(open('vectorizer.pkl', 'rb'))
model = pickle.load(open('model.pkl', 'rb'))

st.title('SMS/Email Spam Classifier')

input_str = st.text_area('Enter your message')
if st.button('Predict'):
    # 1. Preprocess
    transformed_str = transform_text(input_str)
    # 2. Vectorize
    vector_input = tfidf.transform([transformed_str])
    # 3. Predict
    result = model.predict(vector_input)[0]
    # 4. Display
    if result == 1:
        st.header('SPAM')
    else:
        st.header("NOT SPAM")


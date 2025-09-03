import streamlit as st
import pandas as pd
import numpy as np

from transformers import pipeline

st.title("Fine tuning BERT for twitter tweets for multi class sentiment classification")
classifier = pipeline("text-classification", model="bert-base-sentiment-model")

text = st.text_area("Enter the tweet to classify")

if st.button("Predict"):
    result = classifier(text)
    st.write(result)


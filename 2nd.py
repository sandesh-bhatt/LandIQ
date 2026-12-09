import streamlit as st

import streamlit as st
import pickle
import pandas as pd

st.set_page_config(page_title="Viz Demo")

with open('df.pkl', 'rb') as file:
    df = pickle.load(file)
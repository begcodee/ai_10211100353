import streamlit as st

st.set_page_config(page_title="RAG Studio 10211100353", layout="wide")

main_page = st.Page("streamlit_files/rag_app.py", title="RAG Studio", icon="🧠")
navigation = st.navigation([main_page])
navigation.run()

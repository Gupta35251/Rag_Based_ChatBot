import os 
import streamlit as st

import os

os.environ["PATH"] += r";D:\Poppler\Release-25.12.0-0\poppler-25.12.0\Library\bin"

import os
os.environ["PATH"] += r";C:\Program Files\Tesseract-OCR"

from rag_utility import process_document_to_chroma_db,question_answer

working_dir = os.path.dirname(os.path.abspath((__file__)))

st.title("Document RAG")

uploaded_file = st.file_uploader("Upload a pdf file",type=["pdf"])

if uploaded_file is not None:
    # define save path 
    save_path = os.path.join(working_dir,uploaded_file.name)

    # saving file in the directory
    with open(save_path,"wb") as f:
        f.write(uploaded_file.getbuffer())
    
    processed_document = process_document_to_chroma_db(uploaded_file.name)
    st.info("File processed Successfully")

# text widget to get user input
user_question = st.text_area("Write your query here related to document")

if st.button("Answer"):

    answer = question_answer(user_question)
    st.markdown("llama-3.3-70b-versatile")
    st.markdown(answer)
    st.success(f"Source : {uploaded_file.name}")






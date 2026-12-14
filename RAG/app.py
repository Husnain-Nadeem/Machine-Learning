import streamlit as st
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import faiss
from google import genai

st.title("RAG with Streamlit PDF reader ")
api_key = st.text_input("Enter your Google GenAI API Key", type="password")
file = st.file_uploader("Upload a PDF file", type=["pdf"])

# load the embedding model only once
@st.cache_resource
def load_model():
    return SentenceTransformer('all-MiniLM-L6-v2')

model = load_model()

# read the pdf and build the index only once 
@st.cache_resource
def build_index(pdf_bytes_name,file):
    pdf = PdfReader(file)
    text = "".join(page.extract_text() or "" for page in pdf.pages)

    words = text.split()
    chunks = [" ".join(words[i:i + 100]) for i in range(0, len(words), 100)]
    if not chunks:
        return [], None

#Embeddings and Fiass index
    embeddings = model.encode(chunks).astype("float32")
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)
    return chunks, index

if file: 

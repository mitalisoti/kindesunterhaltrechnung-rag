import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# Load environment variables
load_dotenv()

def ingest_pdf(pdf_path):
    print(f"Loading {pdf_path}...")
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()

    print("Chunking text...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100,
        add_start_index=True
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Created {len(chunks)} chunks.")

    print("Initializing embeddings...")
    # Using a popular local embedding model
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    print("Storing chunks in FAISS...")
    vector_db = FAISS.from_documents(chunks, embeddings)
    
    print("Saving FAISS index locally...")
    vector_db.save_local("faiss_index")
    
    print("Ingestion complete!")
    return vector_db

if __name__ == "__main__":
    PDF_FILE = "DT_2026.pdf"
    if os.path.exists(PDF_FILE):
        ingest_pdf(PDF_FILE)
    else:
        print(f"Error: {PDF_FILE} not found.")

import os
import pytest
from ingest import ingest_pdf
from rag import setup_rag, query_rag
from langchain_community.vectorstores import FAISS

def test_ingestion():
    # Test if ingestion creates the FAISS index
    if os.path.exists("DT_2026.pdf"):
        vector_db = ingest_pdf("DT_2026.pdf")
        assert os.path.exists("faiss_index")
        assert isinstance(vector_db, FAISS)
    else:
        pytest.skip("DT_2026.pdf not found for testing")

def test_retrieval_logic():
    # Test if we can load the index and retrieve documents
    # (Requires index to be created first)
    if os.path.exists("faiss_index"):
        qa_chain = setup_rag()
        query = "Mindestunterhalt"
        answer, sources = query_rag(query, qa_chain)
        assert len(sources) > 0
        assert isinstance(answer, str)
    else:
        pytest.skip("FAISS index not found for testing")

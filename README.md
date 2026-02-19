# Kindesunterhalt Calculator RAG

A RAG-based system for child maintenance calculations based on the "Düsseldorfer Tabelle 2026".

## Features
- PDF data extraction and chunking.
- Local vector storage using FAISS.
- Question answering using Hugging Face Inference API (Llama 3).
- Comprehensive evaluation pipeline (Precision, Recall, F1-Score).

## Setup
1. Clone the repository.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Create a `.env` file with your Hugging Face API Token:
   ```
   HUGGINGFACEHUB_API_TOKEN=your_token_here
   ```
4. Run ingestion:
   ```bash
   python ingest.py
   ```
5. Run RAG query:
   ```bash
   python rag.py
   ```
6. Run evaluation:
   ```bash
   python eval.py
   ```

## Local Mode (Transformers)
If you have a GPU and want to run via the `transformers` library:
1. Ensure your Hugging Face token is in `.env`.
2. Run:
   ```bash
   python rag.py --transformers
   ```
   *Note: This will download several gigabytes of model data on the first run.*

## Local Mode (Ollama)
If you prefer not to use an API token, you can run the LLM locally using Ollama:
1. Install [Ollama](https://ollama.com/).
2. Pull the Llama 3/mistral model:
   ```bash
   ollama pull mistral
   ```
3. Run RAG in local mode:
   ```bash
   python rag.py --ollama
   ```
4. Run evaluation in local mode:
   ```bash
   python eval.py --ollama
   ```

## Evaluation Results
The system evaluates the generated answers against a ground truth dataset using:
- **Precision:** Ratio of correct keywords in the answer.
- **Recall:** Ratio of expected keywords found in the answer.
- **F1-Score:** Harmonic mean of Precision and Recall.

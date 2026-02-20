"""rag.py — RAG pipeline for Kindesunterhalt.

Handles free-text questions AND explains calculator results.
The calculator (calculator.py) does all exact math; the LLM only explains.
"""
import os
import json
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFaceEndpoint, HuggingFacePipeline
from langchain_ollama import OllamaLLM
from langchain_community.vectorstores import FAISS
from langchain_classic.chains import RetrievalQA
from langchain_classic.prompts import PromptTemplate
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

# Load environment variables
load_dotenv()

_LLM_CACHE = {}

def get_llm(mode="huggingface"):
    """Initialize and return the LLM based on mode (cached)."""
    if mode in _LLM_CACHE:
        return _LLM_CACHE[mode]
    
    if mode == "ollama":
        print("Initializing Local Ollama (Model: phi3:mini)...")
        return OllamaLLM(model="phi3:mini")
    elif mode == "transformers":
        print("Initializing Local Transformers (Model: meta-llama/Llama-3.2-1B-Instruct)...")
        # Using a smaller model for higher compatibility, can be changed to 8B
        model_id = "meta-llama/Llama-3.2-1B-Instruct"
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            device_map="auto",
            load_in_4bit=True, # Requires bitsandbytes
            token=os.getenv("HUGGINGFACEHUB_API_TOKEN")
        )
        pipe = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=512,
            temperature=0.1,
            top_p=0.9
        )
        return HuggingFacePipeline(pipeline=pipe)
    else:
        print("Initializing Hugging Face Inference API...")
        # Using Llama 3 as the default model
        repo_id = "meta-llama/Meta-Llama-3-8B-Instruct"
        
        # Hugging Face Endpoint for generation
        llm = HuggingFaceEndpoint(
            repo_id=repo_id,
            task="text-generation",
            max_new_tokens=512,
            top_k=30,
            temperature=0.1,
            repetition_penalty=1.03,
            huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_API_TOKEN")
        )
    
    _LLM_CACHE[mode] = llm
    return llm

def setup_rag(mode="huggingface"):
    print("Loading FAISS index...")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vector_db = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)

    llm = get_llm(mode=mode)

    prompt_template = """
    You are an expert in German family law and the "Düsseldorfer Tabelle".
    Use the following pieces of context to answer the user's question about child maintenance (Kindesunterhalt).
    If the context doesn't contain the answer, say that you don't know based on the provided document.
    Provide the specific amount or rule mentioned in the text if available.
    
    Context: {context}
    
    Question: {question}
    
    Answer (in German if the question is in German):
    """
    
    PROMPT = PromptTemplate(
        template=prompt_template, input_variables=["context", "question"]
    )

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vector_db.as_retriever(search_kwargs={"k": 3}),
        return_source_documents=True,
        chain_type_kwargs={"prompt": PROMPT}
    )
    
    return qa_chain

def query_rag(query, qa_chain):
    print(f"Querying: {query}")
    result = qa_chain.invoke({"query": query})
    return result["result"], result["source_documents"]


def explain_result(calc_result: dict, qa_chain) -> str:
    """
    Take a result dict from calculator.berechne_gesamt() and ask the LLM
    to explain it in plain German using the Düsseldorf Table context.
    """
    if calc_result.get("fehler"):
        return calc_result.get("meldung", "Unbekannter Fehler.")

    prompt = (
        f"Erkläre dem Benutzer auf Deutsch, warum der monatliche Kindesunterhalt "
        f"{calc_result['zahlbetrag_monatlich']:.2f} EUR beträgt. "
        f"Das Kind ist {calc_result['kind_alter']} Jahre alt ({calc_result['altersgruppe']}). "
        f"Das bereinigte Nettoeinkommen beträgt {calc_result['bereinigtes_nettoeinkommen']:.2f} EUR "
        f"(Einkommensgruppe {calc_result['einkommensgruppe']}, {calc_result['einkommensgruppe_bereich']}). "
        f"Der Tabellenbetrag laut Düsseldorfer Tabelle beträgt {calc_result['tabellenbetrag']:.2f} EUR, "
        f"davon werden {calc_result['kindergeld_abzug']:.2f} EUR Kindergeld abgezogen. "
        + (f"Es liegt ein Mangelfall vor: {calc_result['mangelfall_hinweis']} " if calc_result['mangelfall'] else "")
        + "Bitte erkläre die wichtigsten Regeln kurz und verständlich."
    )
    answer, _ = query_rag(prompt, qa_chain)
    return answer

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run Kindesunterhalt RAG")
    parser.add_argument("--ollama", action="store_true", help="Use local Ollama instead of Hugging Face API")
    parser.add_argument("--transformers", action="store_true", help="Use local Transformers instead of Hugging Face API")
    args = parser.parse_args()

    mode = "huggingface"
    if args.ollama:
        mode = "ollama"
    elif args.transformers:
        mode = "transformers"

    if mode == "huggingface" and not os.getenv("HUGGINGFACEHUB_API_TOKEN"):
        print("Error: HUGGINGFACEHUB_API_TOKEN not found in .env file. Use --ollama or --transformers for local execution.")
    else:
        qa = setup_rag(mode=mode)
        # Example query
        answer, sources = query_rag("Wie hoch ist der Mindestunterhalt für ein Kind bis 5 Jahre ab 2026?", qa)
        print("\nAnswer:", answer)
        if sources:
            print("\nSources:", [s.metadata.get("page") for s in sources])

import json
import os
import re
from rag import setup_rag, query_rag
from dotenv import load_dotenv

load_dotenv()

def calculate_metrics(generated_answer, expected_answer, keywords):
    # Flatten the text and check for keywords
    generated_answer = generated_answer.lower()
    
    hits = 0
    for kw in keywords:
        if kw.lower() in generated_answer:
            hits += 1
    
    precision = hits / len(re.findall(r'\w+', generated_answer)) if len(re.findall(r'\w+', generated_answer)) > 0 else 0
    # More useful definition for this task:
    keyword_precision = hits / len(keywords) if len(keywords) > 0 else 0
    recall = hits / len(keywords) if len(keywords) > 0 else 0
    
    # Let's use a simpler "Hit Rate" and "F1" based on keywords
    f1 = 2 * (keyword_precision * recall) / (keyword_precision + recall) if (keyword_precision + recall) > 0 else 0
    
    return {
        "precision": keyword_precision,
        "recall": recall,
        "f1": f1,
        "hits": hits,
        "total_keywords": len(keywords)
    }

def run_evaluation(mode="huggingface"):
    if not os.path.exists("data/ground_truth.json"):
        print("Ground truth file not found.")
        return

    with open("data/ground_truth.json", "r", encoding="utf-8") as f:
        ground_truth = json.load(f)

    print(f"Initializing RAG for evaluation (Mode: {mode})...")
    qa_chain = setup_rag(mode=mode)
    
    results = []
    
    for entry in ground_truth:
        question = entry["question"]
        expected = entry["expected_answer"]
        keywords = entry["expected_keywords"]
        
        answer, sources = query_rag(question, qa_chain)
        metrics = calculate_metrics(answer, expected, keywords)
        
        results.append({
            "question": question,
            "metrics": metrics,
            "answer": answer
        })
        
        print(f"\nQ: {question}")
        print(f"Metrics: P={metrics['precision']:.2f}, R={metrics['recall']:.2f}, F1={metrics['f1']:.2f}")

    # Aggregated metrics
    avg_p = sum(r["metrics"]["precision"] for r in results) / len(results)
    avg_r = sum(r["metrics"]["recall"] for r in results) / len(results)
    avg_f1 = sum(r["metrics"]["f1"] for r in results) / len(results)
    
    print("\n" + "="*30)
    print("FINAL EVALUATION SUMMARY")
    print(f"Average Precision: {avg_p:.2f}")
    print(f"Average Recall:    {avg_r:.2f}")
    print(f"Average F1-Score:  {avg_f1:.2f}")
    print("="*30)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Evaluate Kindesunterhalt RAG")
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
        run_evaluation(mode=mode)

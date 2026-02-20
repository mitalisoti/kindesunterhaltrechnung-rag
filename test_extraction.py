import json
from document_processor import parse_with_llm

def test_extraction(mode="huggingface"):
    with open("mock_salary_slip.txt", "r", encoding="utf-8") as f:
        text = f.read()
    
    print(f"Testing extraction with mock text using mode: {mode}...")
    data = parse_with_llm(text, llm_mode=mode)
    
    print("\nExtracted Data:")
    print(json.dumps(data, indent=2))
    
    # Simple validation
    if "error" not in data:
        print(f"  - Nettoeinkommen: {data.get('nettoeinkommen')}")
        print(f"  - Alter: {data.get('kind_alter')}")
        print(f"  - Erwerbstätig: {data.get('erwerbstaetig')}")
        print(f"  - Modell: {data.get('custody_model')}")
        print("\n✅ Extraction test completed!")
    else:
        print(f"\n❌ Extraction failed: {data.get('error')}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--ollama", action="store_true")
    args = parser.parse_args()
    
    mode = "ollama" if args.ollama else "huggingface"
    test_extraction(mode=mode)

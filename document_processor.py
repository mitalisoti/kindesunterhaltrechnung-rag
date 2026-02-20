"""
document_processor.py — Document text extraction and LLM-based parsing.

Handles PDF text extraction (pdfplumber) and OCR for images/scans (easyocr).
Parses the extracted text into structured data for the calculator.
"""

import os
import json
import pdfplumber
import easyocr
import cv2
import numpy as np
import fitz  # PyMuPDF
from PIL import Image
from rag import get_llm

def extract_text_from_pdf(pdf_path):
    """Extract text from a PDF file using pdfplumber."""
    text = ""
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
    except Exception as e:
        print(f"Error extracting PDF text: {e}")
    return text

def extract_text_from_image(image_path):
    """Extract text from an image or scanned PDF page using easyocr."""
    reader = easyocr.Reader(['de', 'en']) # German and English
    try:
        results = reader.readtext(image_path, detail=0)
        return "\n".join(results)
    except Exception as e:
        print(f"Error performing OCR: {e}")
        return ""

def process_document(file_path):
    """
    Unified entry point to extract text from PDF or Image.
    If PDF text extraction is empty/low-quality, it falls back to OCR on images.
    """
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".pdf":
        text = extract_text_from_pdf(file_path)
        # Fallback to OCR if no text found (likely a scan)
        if not text.strip():
            print("PDF appears to be a scan. Attempting OCR on pages...")
            ocr_text = ""
            try:
                doc = fitz.open(file_path)
                reader = easyocr.Reader(['de', 'en'])
                for page_num in range(len(doc)):
                    page = doc.load_page(page_num)
                    pix = page.get_pixmap()
                    img_data = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)
                    
                    # easyocr readtext can take numpy array
                    results = reader.readtext(img_data, detail=0)
                    ocr_text += "\n".join(results) + "\n"
                return ocr_text
            except Exception as e:
                return f"ERROR: OCR fallback failed for PDF: {e}"
        return text
    elif ext in [".png", ".jpg", ".jpeg"]:
        return extract_text_from_image(file_path)
    else:
        return f"Unsupported file extension: {ext}"

def parse_with_llm(extracted_text, llm_mode="huggingface"):
    """
    Use the LLM to parse extracted text into structured calculator inputs.
    """
    llm = get_llm(mode=llm_mode)
    
    prompt = f"""
    You are an expert at parsing German salary slips (Entgeltabrechnung/Gehaltsnachweis).
    Analyze the text and extract the specific figures needed.
    
    Return ONLY a JSON object:
    - nettoeinkommen: float (The monthly net amount. Look for: 'Netto-Verdienst', 'Auszahlungsbetrag', 'Überweisung', 'Netto-Bezüge')
    - kind_alter: int (Child's age in years)
    - erwerbstaetig: boolean (true if this is a salary slip for employment)
    - custody_model: string (e.g., 'Residenzmodell', 'Wechselmodell')
    - mehrbedarf: float (ongoing extras like Kita)
    - sonderbedarf: float (one-time extras)
    
    Rules:
    1. If the net income is found as a string like '2.800,00', convert it to 2800.0.
    2. If a value is missing, return null.
    3. Return ONLY valid JSON, no other text.
    
    Text:
    {extracted_text}
    
    JSON:
    """
    
    try:
        response = llm.invoke(prompt)
        # Clean up response to ensure it's just JSON
        # Most LLMs might include extra text, we try to find the first '{' and last '}'
        start = response.find("{")
        end = response.rfind("}") + 1
        if start != -1 and end != -1:
            json_str = response[start:end]
            return json.loads(json_str)
        else:
            return {"error": "Could not parse JSON from LLM response", "raw": response}
    except Exception as e:
        return {"error": f"LLM Parsing failed: {e}"}

if __name__ == "__main__":
    # Test stub
    # text = process_document("some_salary_slip.pdf")
    # data = parse_with_llm(text)
    # print(json.dumps(data, indent=2))
    pass

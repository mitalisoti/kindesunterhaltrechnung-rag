from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Optional, List, Any
from calculator import berechne_gesamt, TABELLE, RULES
from rag import setup_rag, explain_result
import uvicorn
import os
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(
    title="Kindesunterhalt Calculator API 2026",
    description="""
    This API calculates child support (Kindesunterhalt) according to the Düsseldorfer Tabelle 2026.
    
    It handles:
    * **Net Income Deductions**: 5% flat rate, retirement, insurance, debts, etc.
    * **Table Lookup**: Automatically finds the correct income group and age bracket.
    * **Kindergeld**: Deducts 50% for minors or 100% for adult children.
    * **Selbstbehalt**: Checks if the paying parent retains enough for themselves (Mangelfall).
    * **AI Explanation**: Optional RAG-based explanation of the result in plain German.
    """,
    version="1.1.0"
)

# RAG cache
rag_chains = {}

class CalculationInput(BaseModel):
    nettoeinkommen: float = Field(..., description="Monthly net salary in EUR", json_schema_extra={"example": 2500.0})
    kind_alter: int = Field(..., description="Age of the child in years", json_schema_extra={"example": 7})
    erwerbstaetig: bool = Field(True, description="Whether the paying parent is currently employed")
    arbeitskosten_pauschal: bool = Field(True, description="Use 5% flat rate for work expenses")
    arbeitskosten_betrag: float = Field(0.0, description="Exact work expenses (if not flat-rate)")
    altersvorsorge: float = Field(0.0, description="Private retirement savings per month")
    krankenversicherung: float = Field(0.0, description="Private health/care insurance per month")
    schulden: float = Field(0.0, description="Necessary debts/loans per month")
    fahrtkosten: float = Field(0.0, description="Increased commuting costs per month")
    doppelte_haushaltsfuehrung: float = Field(0.0, description="Double household costs per month")
    umgangskosten: float = Field(0.0, description="Visitation costs per month")
    weitere_kinder_kosten: float = Field(0.0, description="Support costs for other children")
    krankheitskosten: float = Field(0.0, description="Unreimbursed medical costs")
    mehrbedarf: float = Field(0.0, description="Ongoing extra needs (e.g., daycare)")
    sonderbedarf: float = Field(0.0, description="One-time unexpected costs")
    explain: bool = Field(False, description="Whether to generate an AI explanation using RAG")
    rag_mode: str = Field("ollama", description="RAG mode: 'ollama' or 'huggingface'")

class CalculationResponse(BaseModel):
    kind_alter: int
    altersgruppe: str
    nettoeinkommen_eingabe: float
    bereinigtes_nettoeinkommen: float
    einkommensgruppe: int
    einkommensgruppe_bereich: str
    tabellenprozent: int
    tabellenbetrag: float
    kindergeld_abzug: float
    zahlbetrag_vor_selbstbehalt: float
    selbstbehalt: float
    mangelfall: bool
    mangelfall_hinweis: Optional[str]
    zahlbetrag_monatlich: float
    mehrbedarf: float
    sonderbedarf: float
    gesamtbetrag_monatlich: float
    explanation: Optional[str] = None
    breakdown: dict

@app.get("/", tags=["General"])
async def root():
    return {
        "message": "Welcome to the Kindesunterhalt Calculator API.",
        "docs": "/docs",
        "endpoints": {
            "calculate": "/calculate (POST)",
            "table": "/table (GET)",
            "rules": "/rules (GET)"
        }
    }

@app.get("/health", tags=["General"])
async def health():
    return {"status": "healthy"}

@app.get("/table", tags=["Data"])
async def get_table():
    """Returns the full Düsseldorf Table 2026 data."""
    return TABELLE

@app.get("/rules", tags=["Data"])
async def get_rules():
    """Returns the calculation rules (Kindergeld, Selbstbehalt, etc.)."""
    return RULES

@app.post("/calculate", response_model=CalculationResponse, tags=["Calculator"])
async def calculate(input_data: CalculationInput):
    """
    Calculate child support based on the provided inputs.
    Optional: Set 'explain' to true to get an AI-generated explanation.
    """
    try:
        # Pydantic V2 uses model_dump()
        result = berechne_gesamt(input_data.model_dump())
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Calculation error: {str(e)}")

    if result.get("fehler"):
        raise HTTPException(status_code=400, detail=result.get("meldung"))

    # RAG explanation
    explanation = None
    if input_data.explain:
        mode = input_data.rag_mode
        if mode not in rag_chains:
            try:
                rag_chains[mode] = setup_rag(mode=mode)
            except Exception as e:
                explanation = f"AI Explanation unavailable (RAG init error): {str(e)}"
        
        if mode in rag_chains and not explanation:
            try:
                explanation = explain_result(result, rag_chains[mode])
            except Exception as e:
                explanation = f"Error generating explanation: {str(e)}"

    result["explanation"] = explanation
    return result

if __name__ == "__main__":
    print("Starting Kindesunterhalt API...")
    print("Swagger docs available at: http://127.0.0.1:8000/docs")
    uvicorn.run(app, host="127.0.0.1", port=8000)


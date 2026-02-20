"""
main.py — Interactive Kindesunterhalt Calculator CLI.

Walks the user through all inputs step-by-step, calculates the exact
monthly child support using the Düsseldorfer Tabelle 2026, and optionally
uses the RAG pipeline to explain the result in plain German.

Usage:
    python main.py                    # calculator only
    python main.py --ollama           # + LLM explanation via Ollama
    python main.py --huggingface      # + LLM explanation via HuggingFace API
"""

import argparse
import sys
from calculator import berechne_gesamt, formatiere_ergebnis
from document_processor import process_document, parse_with_llm
import os


def frage_float(text: str, default: float = 0.0, min_val: float = 0.0) -> float:
    """Ask for a float value with a default."""
    while True:
        raw = input(f"  {text} [{default}]: ").strip()
        if raw == "":
            return default
        try:
            val = float(raw.replace(",", "."))
            if val < min_val:
                print(f"    ⚠️  Bitte einen Betrag ≥ {min_val} eingeben.")
                continue
            return val
        except ValueError:
            print("    ⚠️  Bitte eine Zahl eingeben (z.B. 2500 oder 2500.50).")


def frage_int(text: str, default: int = 0, min_val: int = 0, max_val: int = 99) -> int:
    """Ask for an integer value with a default."""
    while True:
        raw = input(f"  {text} [{default}]: ").strip()
        if raw == "":
            return default
        try:
            val = int(raw)
            if not (min_val <= val <= max_val):
                print(f"    ⚠️  Bitte einen Wert zwischen {min_val} und {max_val} eingeben.")
                continue
            return val
        except ValueError:
            print("    ⚠️  Bitte eine ganze Zahl eingeben.")


def frage_ja_nein(text: str, default: bool = True) -> bool:
    """Ask a yes/no question."""
    default_str = "J" if default else "N"
    while True:
        raw = input(f"  {text} (J/N) [{default_str}]: ").strip().upper()
        if raw == "":
            return default
        if raw in ("J", "JA", "Y", "YES"):
            return True
        if raw in ("N", "NEIN", "NO"):
            return False
        print("    ⚠️  Bitte J oder N eingeben.")


def sammle_eingaben(llm_mode: str = "huggingface") -> dict:
    """Interactively collect all inputs from the user."""
    print()
    print("╔══════════════════════════════════════════════════════╗")
    print("║     KINDESUNTERHALT RECHNER 2026 (Düsseldorfer Tabelle) ║")
    print("╚══════════════════════════════════════════════════════╝")
    print()
    print("Bitte alle Angaben zum zahlungspflichtigen Elternteil machen.")
    print("Drücken Sie ENTER um den Standardwert zu übernehmen.\n")

    extracted_data = {}
    if frage_ja_nein("Möchten Sie Dokumente (z.B. Gehaltsnachweis) für die automatische Erkennung nutzen?", default=False):
        file_path = input("  Bitte Pfad zum Dokument eingeben (PDF oder Bild): ").strip()
        if os.path.exists(file_path):
            print(f"  ⏳ Verarbeite {os.path.basename(file_path)}...")
            text = process_document(file_path)
            # Use the provided LLM mode for extraction
            data = parse_with_llm(text, llm_mode=llm_mode)
            if "error" not in data:
                print("  ✅ Daten erfolgreich extrahiert.")
                extracted_data = data
            else:
                print(f"  ⚠️  Extraktion fehlgeschlagen: {data.get('error')}")
        else:
            print(f"  ⚠️  Datei nicht gefunden: {file_path}")

    eingabe = {}

    # ── 1. Income ──────────────────────────────────────────────────────────
    print("━" * 54)
    print("1. EINKOMMEN")
    print("━" * 54)
    # Use extracted value if available and not None
    def_netto = extracted_data.get("nettoeinkommen") if extracted_data.get("nettoeinkommen") is not None else 0.0
    eingabe["nettoeinkommen"] = frage_float(
        "Nettogehalt pro Monat (€)", default=def_netto, min_val=0
    )
    def_erwerb = extracted_data.get("erwerbstaetig") if extracted_data.get("erwerbstaetig") is not None else True
    eingabe["erwerbstaetig"] = frage_ja_nein("Sind Sie derzeit erwerbstätig?", default=def_erwerb)

    # ── 2. Work expenses ──────────────────────────────────────────────────
    print()
    print("━" * 54)
    print("2. BERUFSBEDINGTE AUFWENDUNGEN")
    print("━" * 54)
    print("  Viele Gerichte akzeptieren pauschal 5% (min. 50€, max. 150€).")
    pauschal = frage_ja_nein("Pauschale 5% verwenden?", default=True)
    eingabe["arbeitskosten_pauschal"] = pauschal
    if not pauschal:
        eingabe["arbeitskosten_betrag"] = frage_float(
            "Tatsächliche Berufsausgaben pro Monat (€)"
        )

    # ── 3. Other deductions ───────────────────────────────────────────────
    print()
    print("━" * 54)
    print("3. WEITERE ABZÜGE (0 = kein Abzug)")
    print("━" * 54)
    eingabe["altersvorsorge"] = frage_float(
        "Private Altersvorsorge (Riester/Rürup/Rente) pro Monat (€)"
    )
    eingabe["krankenversicherung"] = frage_float(
        "Private Kranken-/Pflegeversicherung pro Monat (€)"
    )
    eingabe["schulden"] = frage_float(
        "Notwendige Kredite/Verbindlichkeiten pro Monat (€)"
    )
    if pauschal:
        print("  (Erhöhte Fahrtkosten: nur Mehrkosten über die 5%-Pauschale hinaus angeben)")
    eingabe["fahrtkosten"] = frage_float(
        "Erhöhte Fahrtkosten pro Monat (€)"
    )
    eingabe["doppelte_haushaltsfuehrung"] = frage_float(
        "Doppelte Haushaltsführung pro Monat (€)"
    )
    eingabe["umgangskosten"] = frage_float(
        "Umgangskosten (Reisen zum Kind) pro Monat (€)"
    )
    eingabe["weitere_kinder_kosten"] = frage_float(
        "Unterhaltskosten für weitere Kinder pro Monat (€)"
    )
    eingabe["krankheitskosten"] = frage_float(
        "Nicht erstattete Krankheitskosten pro Monat (€)"
    )

    # ── 4. Child details ───────────────────────────────────────────────────
    print()
    print("━" * 54)
    print("4. KIND")
    print("━" * 54)
    def_alter = extracted_data.get("kind_alter") if extracted_data.get("kind_alter") is not None else 0
    eingabe["kind_alter"] = frage_int(
        "Alter des Kindes (Jahre)", default=def_alter, min_val=0, max_val=30
    )

    # ── 5. Extra costs ─────────────────────────────────────────────────────
    print()
    print("━" * 54)
    print("5. BESONDERE KOSTEN")
    print("━" * 54)
    def_mehr = extracted_data.get("mehrbedarf") if extracted_data.get("mehrbedarf") is not None else 0.0
    eingabe["mehrbedarf"] = frage_float(
        "Mehrbedarf (laufend, z.B. Kita-Gebühr, Nachhilfe) pro Monat (€)", default=def_mehr
    )
    def_sonder = extracted_data.get("sonderbedarf") if extracted_data.get("sonderbedarf") is not None else 0.0
    eingabe["sonderbedarf"] = frage_float(
        "Sonderbedarf (einmalig, z.B. Arztkosten) einmaliger Betrag (€)", default=def_sonder
    )

    return eingabe


def erklaere_mit_rag(result: dict, mode: str) -> None:
    """Call the RAG pipeline to explain the calculation result."""
    try:
        from rag import setup_rag, explain_result
        print("\n⏳ Lade RAG-System für Erklärung...")
        qa_chain = setup_rag(mode=mode)
        erklarung = explain_result(result, qa_chain)
        print("\n" + "─" * 54)
        print("  ERKLÄRUNG (KI-gestützt):")
        print("─" * 54)
        print(erklarung)
    except ImportError as e:
        print(f"\n⚠️  RAG-Erklärung nicht verfügbar: {e}")


def main():
    parser = argparse.ArgumentParser(
        description="Kindesunterhalt Rechner 2026 — interaktiver CLI"
    )
    parser.add_argument("--ollama", action="store_true",
                        help="Erkärung via lokalem Ollama (phi3:mini)")
    parser.add_argument("--huggingface", action="store_true",
                        help="Erklärung via HuggingFace Inference API")
    args = parser.parse_args()

    # ── Collect inputs ────────────────────────────────────────────────────
    mode = "ollama" if args.ollama else "huggingface"
    
    # Pre-load LLM if a mode is selected
    if args.ollama or args.huggingface:
        from rag import get_llm
        get_llm(mode=mode)
    
    try:
        eingabe = sammle_eingaben(llm_mode=mode)
    except KeyboardInterrupt:
        print("\n\nAbgebrochen.")
        sys.exit(0)

    # ── Calculate ─────────────────────────────────────────────────────────
    print("\n⏳ Berechne...")
    result = berechne_gesamt(eingabe)

    # ── Print result ──────────────────────────────────────────────────────
    print(formatiere_ergebnis(result))

    # ── Optional: RAG explanation ─────────────────────────────────────────
    if not result.get("fehler"):
        if args.ollama:
            erklaere_mit_rag(result, mode="ollama")
        elif args.huggingface:
            erklaere_mit_rag(result, mode="huggingface")
        else:
            print("💡 Tipp: Führen Sie 'python main.py --ollama' aus für eine KI-Erklärung.\n")


if __name__ == "__main__":
    main()

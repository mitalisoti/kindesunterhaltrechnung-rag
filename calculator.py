"""
calculator.py — Deterministic Kindesunterhalt calculator for Germany.

Uses the Düsseldorfer Tabelle 2026 and official calculation rules.
No LLM involved — all math is exact and rule-based.

Usage:
    from calculator import berechne_gesamt
    result = berechne_gesamt(input_dict)
"""

import json
import math
import os

# ── Load data files once at module import ────────────────────────────────────
_BASE = os.path.dirname(os.path.abspath(__file__))

with open(os.path.join(_BASE, "data", "duesseldorfer_tabelle_2026.json"), encoding="utf-8") as f:
    TABELLE = json.load(f)

with open(os.path.join(_BASE, "data", "calculation_rules.json"), encoding="utf-8") as f:
    RULES = json.load(f)


# ── Helper: round to nearest 0.50 (Düsseldorf Table rounding) ───────────────
def _runde(betrag: float) -> float:
    return math.floor(betrag * 2) / 2


# ── Step 1: Determine child's age group ─────────────────────────────────────
def altersgruppe(alter_jahre: int) -> str:
    """Return the age group key for a child of the given age."""
    if alter_jahre <= 5:
        return "0_5"
    elif alter_jahre <= 11:
        return "6_11"
    elif alter_jahre <= 17:
        return "12_17"
    else:
        return "18_plus"


# ── Step 2: Calculate bereinigtes Nettoeinkommen ────────────────────────────
def berechne_bereinigtes_nettoeinkommen(
    nettoeinkommen: float,
    arbeitskosten_pauschal: bool = True,
    arbeitskosten_betrag: float = 0.0,
    altersvorsorge: float = 0.0,
    krankenversicherung: float = 0.0,
    schulden: float = 0.0,
    fahrtkosten: float = 0.0,
    doppelte_haushaltsfuehrung: float = 0.0,
    umgangskosten: float = 0.0,
    weitere_kinder_kosten: float = 0.0,
    krankheitskosten: float = 0.0,
) -> dict:
    """
    Apply all allowed deductions to the net income and return
    the adjusted net income (bereinigtes Nettoeinkommen) with a full breakdown.
    """
    breakdown = {"Nettoeinkommen (Brutto-Ausgangspunkt)": round(nettoeinkommen, 2)}

    # A) Work-related expenses
    pk = RULES["arbeitskosten_pauschal"]
    if arbeitskosten_pauschal:
        flat = nettoeinkommen * pk["prozent"] / 100
        flat = max(pk["minimum_eur"], min(flat, pk["maximum_eur"]))
        abzug_arbeit = flat
        breakdown[f"Berufsbedingte Aufwendungen ({pk['prozent']}% pauschal)"] = -round(abzug_arbeit, 2)
    else:
        abzug_arbeit = max(0.0, arbeitskosten_betrag)
        breakdown["Berufsbedingte Aufwendungen (belegter Betrag)"] = -round(abzug_arbeit, 2)

    # B) Private retirement savings
    if altersvorsorge > 0:
        breakdown["Private Altersvorsorge"] = -round(altersvorsorge, 2)

    # C) Health/care insurance
    if krankenversicherung > 0:
        breakdown["Kranken- / Pflegeversicherung"] = -round(krankenversicherung, 2)

    # D) Necessary debts
    if schulden > 0:
        breakdown["Notwendige Verbindlichkeiten"] = -round(schulden, 2)

    # E) Additional commuting costs (beyond the 5% flat already counted)
    if fahrtkosten > 0 and arbeitskosten_pauschal:
        # Only the excess above what the 5% flat covers is added
        breakdown["Erhöhte Fahrtkosten (Mehrkosten)"] = -round(fahrtkosten, 2)
    elif fahrtkosten > 0 and not arbeitskosten_pauschal:
        breakdown["Fahrtkosten"] = -round(fahrtkosten, 2)

    # F) Double household
    if doppelte_haushaltsfuehrung > 0:
        breakdown["Doppelte Haushaltsführung"] = -round(doppelte_haushaltsfuehrung, 2)

    # G) Visitation costs
    if umgangskosten > 0:
        breakdown["Umgangskosten"] = -round(umgangskosten, 2)

    # H) Costs for other children
    if weitere_kinder_kosten > 0:
        breakdown["Kosten weitere Kinder"] = -round(weitere_kinder_kosten, 2)

    # I) Illness costs
    if krankheitskosten > 0:
        breakdown["Krankheitskosten"] = -round(krankheitskosten, 2)

    total_abzuege = (
        abzug_arbeit
        + altersvorsorge
        + krankenversicherung
        + schulden
        + fahrtkosten
        + doppelte_haushaltsfuehrung
        + umgangskosten
        + weitere_kinder_kosten
        + krankheitskosten
    )

    bereinigt = nettoeinkommen - total_abzuege
    breakdown["= Bereinigtes Nettoeinkommen"] = round(bereinigt, 2)

    return {"bereinigtes_nettoeinkommen": round(bereinigt, 2), "breakdown": breakdown}


# ── Step 3: Find Düsseldorf Table income group ───────────────────────────────
def finde_einkommensgruppe(bereinigtes_netto: float) -> dict | None:
    """
    Return the income group entry for the given adjusted net income.
    Returns None if income exceeds the table (> 9200 EUR → individual assessment).
    """
    for gruppe in TABELLE["einkommensgruppen"]:
        if bereinigtes_netto <= gruppe["netto_max"]:
            return gruppe
    return None  # Above table — individual case


# ── Step 4: Compute table amount (Tabellenbetrag) ───────────────────────────
def berechne_tabellenbetrag(gruppe: dict, altersgruppe_key: str) -> float:
    """
    Compute the raw table amount for the given income group and age group.
    Formula: Mindestunterhalt_basis × (prozent / 100), rounded to nearest 0.50.
    """
    basis = TABELLE["mindestunterhalt_basis"][altersgruppe_key]
    prozent = gruppe["prozent"]
    return _runde(basis * prozent / 100)


# ── Step 5: Kindergeld deduction ─────────────────────────────────────────────
def berechne_kindergeld_abzug(altersgruppe_key: str) -> float:
    """Return the Kindergeld amount to be deducted from the table amount."""
    kg = RULES["kindergeld"]
    monatlich = kg["monatlich_pro_kind"]
    if altersgruppe_key == "18_plus":
        return monatlich * kg["abzug_volljahrig_prozent"] / 100
    else:
        return monatlich * kg["abzug_minderjaehrig_prozent"] / 100


# ── Step 6: Check Selbstbehalt / Mangelfall ──────────────────────────────────
def pruefe_selbstbehalt(bereinigtes_netto: float, zahlbetrag: float, erwerbstaetig: bool) -> dict:
    """
    Check if the paying parent can actually pay the calculated amount
    while retaining their Selbstbehalt (minimum self-support).
    Returns adjusted payment and Mangelfall flag.
    """
    sb_regel = RULES["selbstbehalt"]
    selbstbehalt = sb_regel["erwerbstaetig"] if erwerbstaetig else sb_regel["nicht_erwerbstaetig"]

    verfuegbar = bereinigtes_netto - selbstbehalt

    if verfuegbar <= 0:
        return {
            "mangelfall": True,
            "selbstbehalt": selbstbehalt,
            "verfuegbar_fuer_unterhalt": 0.0,
            "zahlbetrag_angepasst": 0.0,
            "hinweis": "Mangelfall: Einkommen deckt nicht einmal den Selbstbehalt. Unterhalt nicht zahlbar ohne gerichtliche Prüfung."
        }
    elif verfuegbar < zahlbetrag:
        return {
            "mangelfall": True,
            "selbstbehalt": selbstbehalt,
            "verfuegbar_fuer_unterhalt": round(verfuegbar, 2),
            "zahlbetrag_angepasst": round(verfuegbar, 2),
            "hinweis": f"Mangelfall: Nur {verfuegbar:.2f} EUR verfügbar (weniger als der Tabellenbetrag). Gerichtliche Klärung empfohlen."
        }
    else:
        return {
            "mangelfall": False,
            "selbstbehalt": selbstbehalt,
            "verfuegbar_fuer_unterhalt": round(verfuegbar, 2),
            "zahlbetrag_angepasst": round(zahlbetrag, 2),
            "hinweis": None
        }


# ── Main entry point ──────────────────────────────────────────────────────────
def berechne_gesamt(eingabe: dict) -> dict:
    """
    Full Kindesunterhalt calculation.

    Required keys in `eingabe`:
        nettoeinkommen (float)         — monthly net salary
        kind_alter (int)               — child's age in years
        erwerbstaetig (bool)           — is the paying parent employed?

    Optional keys in `eingabe` (all default to 0 / flat-rate):
        arbeitskosten_pauschal (bool)  — use 5% flat rate (default True)
        arbeitskosten_betrag (float)   — exact work expenses (if not flat)
        altersvorsorge (float)
        krankenversicherung (float)
        schulden (float)
        fahrtkosten (float)
        doppelte_haushaltsfuehrung (float)
        umgangskosten (float)
        weitere_kinder_kosten (float)
        krankheitskosten (float)
        mehrbedarf (float)             — ongoing extras (Kita, Nachhilfe…)
        sonderbedarf (float)           — one-time unexpected costs

    Returns a detailed result dict.
    """
    netto = float(eingabe["nettoeinkommen"])
    alter = int(eingabe["kind_alter"])
    erwerbstaetig = bool(eingabe.get("erwerbstaetig", True))

    # ── Deductions ────────────────────────────────────────────────────
    schritt1 = berechne_bereinigtes_nettoeinkommen(
        nettoeinkommen=netto,
        arbeitskosten_pauschal=eingabe.get("arbeitskosten_pauschal", True),
        arbeitskosten_betrag=float(eingabe.get("arbeitskosten_betrag", 0)),
        altersvorsorge=float(eingabe.get("altersvorsorge", 0)),
        krankenversicherung=float(eingabe.get("krankenversicherung", 0)),
        schulden=float(eingabe.get("schulden", 0)),
        fahrtkosten=float(eingabe.get("fahrtkosten", 0)),
        doppelte_haushaltsfuehrung=float(eingabe.get("doppelte_haushaltsfuehrung", 0)),
        umgangskosten=float(eingabe.get("umgangskosten", 0)),
        weitere_kinder_kosten=float(eingabe.get("weitere_kinder_kosten", 0)),
        krankheitskosten=float(eingabe.get("krankheitskosten", 0)),
    )
    bereinigt = schritt1["bereinigtes_nettoeinkommen"]

    # ── Age group ─────────────────────────────────────────────────────
    ag_key = altersgruppe(alter)
    ag_label = TABELLE["altersgruppen"][ag_key]

    # ── Income group ──────────────────────────────────────────────────
    gruppe = finde_einkommensgruppe(bereinigt)
    if gruppe is None:
        return {
            "fehler": True,
            "meldung": (
                f"Bereinigtes Nettoeinkommen ({bereinigt:.2f} EUR) übersteigt 9.200 EUR. "
                "Die Düsseldorfer Tabelle gilt nicht mehr. Bitte wenden Sie sich an einen Rechtsanwalt."
            ),
            "bereinigtes_nettoeinkommen": bereinigt,
            "breakdown": schritt1["breakdown"],
        }

    # ── Table amount ──────────────────────────────────────────────────
    tabellenbetrag = berechne_tabellenbetrag(gruppe, ag_key)

    # ── Kindergeld deduction ──────────────────────────────────────────
    kg_abzug = berechne_kindergeld_abzug(ag_key)
    zahlbetrag_vor_selbstbehalt = round(tabellenbetrag - kg_abzug, 2)

    # ── Selbstbehalt / Mangelfall ─────────────────────────────────────
    sb_check = pruefe_selbstbehalt(bereinigt, zahlbetrag_vor_selbstbehalt, erwerbstaetig)
    zahlbetrag_final = sb_check["zahlbetrag_angepasst"]

    # ── Mehrbedarf & Sonderbedarf ─────────────────────────────────────
    mehrbedarf = float(eingabe.get("mehrbedarf", 0))
    sonderbedarf = float(eingabe.get("sonderbedarf", 0))
    gesamtbetrag = round(zahlbetrag_final + mehrbedarf + sonderbedarf, 2)

    return {
        "fehler": False,
        # Input summary
        "kind_alter": alter,
        "altersgruppe": ag_label,
        "nettoeinkommen_eingabe": netto,
        # Step-by-step
        "bereinigtes_nettoeinkommen": bereinigt,
        "breakdown": schritt1["breakdown"],
        # Table lookup
        "einkommensgruppe": gruppe["gruppe"],
        "einkommensgruppe_bereich": f"{gruppe['netto_min']} – {gruppe['netto_max']} EUR",
        "tabellenprozent": gruppe["prozent"],
        "tabellenbetrag": tabellenbetrag,
        # Kindergeld
        "kindergeld_abzug": kg_abzug,
        "zahlbetrag_vor_selbstbehalt": zahlbetrag_vor_selbstbehalt,
        # Selbstbehalt
        "selbstbehalt": sb_check["selbstbehalt"],
        "mangelfall": sb_check["mangelfall"],
        "mangelfall_hinweis": sb_check.get("hinweis"),
        # Final
        "zahlbetrag_monatlich": zahlbetrag_final,
        "mehrbedarf": mehrbedarf,
        "sonderbedarf": sonderbedarf,
        "gesamtbetrag_monatlich": gesamtbetrag,
    }


# ── Pretty-print helper ───────────────────────────────────────────────────────
def formatiere_ergebnis(result: dict) -> str:
    """Return a human-readable German summary of the calculation result."""
    if result.get("fehler"):
        return f"\n⚠️  {result['meldung']}\n"

    lines = [
        "",
        "═" * 52,
        "  KINDESUNTERHALT BERECHNUNG 2026",
        "═" * 52,
        "",
        f"  Kind:              {result['kind_alter']} Jahre ({result['altersgruppe']})",
        f"  Nettoeinkommen:    {result['nettoeinkommen_eingabe']:>10.2f} EUR",
        "",
        "  Abzüge:",
    ]
    breakdown = result["breakdown"]
    for label, betrag in breakdown.items():
        if label.startswith("="):
            continue
        if label != "Nettoeinkommen (Brutto-Ausgangspunkt)":
            lines.append(f"    {label:<38} {betrag:>8.2f} EUR")

    lines += [
        f"  {'─'*48}",
        f"  Bereinigtes Nettoeinkommen:    {result['bereinigtes_nettoeinkommen']:>10.2f} EUR",
        "",
        f"  Einkommensgruppe:  {result['einkommensgruppe']} ({result['einkommensgruppe_bereich']})",
        f"  Tabellenbetrag ({result['tabellenprozent']}%):        {result['tabellenbetrag']:>10.2f} EUR",
        f"  − Kindergeld (50%):              {result['kindergeld_abzug']:>10.2f} EUR",
        f"  {'─'*48}",
        f"  Zahlbetrag (vor Selbstbehalt): {result['zahlbetrag_vor_selbstbehalt']:>10.2f} EUR",
        f"  Selbstbehalt:                  {result['selbstbehalt']:>10.2f} EUR",
    ]

    if result["mangelfall"]:
        lines.append(f"\n  ⚠️  MANGELFALL: {result['mangelfall_hinweis']}")

    lines += [
        "",
        f"  Monatlicher Unterhalt:         {result['zahlbetrag_monatlich']:>10.2f} EUR",
    ]
    if result["mehrbedarf"] > 0:
        lines.append(f"  + Mehrbedarf:                  {result['mehrbedarf']:>10.2f} EUR")
    if result["sonderbedarf"] > 0:
        lines.append(f"  + Sonderbedarf (einmalig):     {result['sonderbedarf']:>10.2f} EUR")

    lines += [
        f"  {'═'*48}",
        f"  GESAMTBETRAG:                  {result['gesamtbetrag_monatlich']:>10.2f} EUR",
        "═" * 52,
        "",
    ]
    return "\n".join(lines)


# ── Quick self-test ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    test = {
        "nettoeinkommen": 2000,
        "kind_alter": 3,
        "erwerbstaetig": True,
        "arbeitskosten_pauschal": True,
    }
    r = berechne_gesamt(test)
    print(formatiere_ergebnis(r))

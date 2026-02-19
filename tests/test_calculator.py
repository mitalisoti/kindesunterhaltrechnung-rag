"""
tests/test_calculator.py — Unit tests for the Kindesunterhalt calculator.

Reference values based on Düsseldorfer Tabelle 2026.
Run with: python -m pytest tests/test_calculator.py -v
"""

import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from calculator import (
    altersgruppe,
    berechne_bereinigtes_nettoeinkommen,
    finde_einkommensgruppe,
    berechne_tabellenbetrag,
    berechne_kindergeld_abzug,
    pruefe_selbstbehalt,
    berechne_gesamt,
    formatiere_ergebnis,
)


# ── Age group tests ────────────────────────────────────────────────────────────
class TestAltersgruppe:
    def test_baby(self):
        assert altersgruppe(0) == "0_5"

    def test_5_jahre(self):
        assert altersgruppe(5) == "0_5"

    def test_6_jahre(self):
        assert altersgruppe(6) == "6_11"

    def test_11_jahre(self):
        assert altersgruppe(11) == "6_11"

    def test_12_jahre(self):
        assert altersgruppe(12) == "12_17"

    def test_17_jahre(self):
        assert altersgruppe(17) == "12_17"

    def test_18_jahre(self):
        assert altersgruppe(18) == "18_plus"

    def test_25_jahre(self):
        assert altersgruppe(25) == "18_plus"


# ── Deduction tests ────────────────────────────────────────────────────────────
class TestBereinigung:
    def test_5_prozent_pauschal_standard(self):
        """5% of 2000€ = 100€, within 50–150 range."""
        r = berechne_bereinigtes_nettoeinkommen(nettoeinkommen=2000)
        assert r["bereinigtes_nettoeinkommen"] == pytest.approx(1900.0)

    def test_5_prozent_pauschal_minimum(self):
        """5% of 500€ = 25€ → capped at minimum 50€."""
        r = berechne_bereinigtes_nettoeinkommen(nettoeinkommen=500)
        assert r["bereinigtes_nettoeinkommen"] == pytest.approx(450.0)

    def test_5_prozent_pauschal_maximum(self):
        """5% of 5000€ = 250€ → capped at maximum 150€."""
        r = berechne_bereinigtes_nettoeinkommen(nettoeinkommen=5000)
        assert r["bereinigtes_nettoeinkommen"] == pytest.approx(4850.0)

    def test_exakte_arbeitskosten(self):
        r = berechne_bereinigtes_nettoeinkommen(
            nettoeinkommen=3000,
            arbeitskosten_pauschal=False,
            arbeitskosten_betrag=200
        )
        assert r["bereinigtes_nettoeinkommen"] == pytest.approx(2800.0)

    def test_alle_abzuege(self):
        r = berechne_bereinigtes_nettoeinkommen(
            nettoeinkommen=3000,
            arbeitskosten_pauschal=True,    # 5% of 3000 = 150 (at cap)
            altersvorsorge=100,
            krankenversicherung=50,
            schulden=200,
        )
        # 3000 - 150 - 100 - 50 - 200 = 2500
        assert r["bereinigtes_nettoeinkommen"] == pytest.approx(2500.0)


# ── Income group lookup ────────────────────────────────────────────────────────
class TestEinkommensgruppe:
    def test_gruppe_1_untere_grenze(self):
        g = finde_einkommensgruppe(1000)
        assert g["gruppe"] == 1

    def test_gruppe_1_obere_grenze(self):
        g = finde_einkommensgruppe(2100)
        assert g["gruppe"] == 1

    def test_gruppe_2(self):
        g = finde_einkommensgruppe(2300)
        assert g["gruppe"] == 2

    def test_gruppe_5(self):
        g = finde_einkommensgruppe(3500)
        assert g["gruppe"] == 5

    def test_gruppe_15(self):
        g = finde_einkommensgruppe(9000)
        assert g["gruppe"] == 15

    def test_ueber_tabelle(self):
        """Above 9200€ should return None (individual assessment)."""
        g = finde_einkommensgruppe(10000)
        assert g is None


# ── Table amount ───────────────────────────────────────────────────────────────
class TestTabellenbetrag:
    def test_gruppe1_altersgruppe_0_5(self):
        """Gruppe 1 = 100% of Mindestunterhalt 482€ = 482.00."""
        gruppe = {"gruppe": 1, "prozent": 100}
        betrag = berechne_tabellenbetrag(gruppe, "0_5")
        assert betrag == pytest.approx(482.0)

    def test_gruppe2_altersgruppe_0_5(self):
        """Gruppe 2 = 105% of 482€ = 506.10 → rounded to 506.0."""
        gruppe = {"gruppe": 2, "prozent": 105}
        betrag = berechne_tabellenbetrag(gruppe, "0_5")
        assert betrag == pytest.approx(506.0)  # floor to nearest 0.50

    def test_gruppe1_altersgruppe_12_17(self):
        """Gruppe 1 = 100% of Mindestunterhalt 649€."""
        gruppe = {"gruppe": 1, "prozent": 100}
        betrag = berechne_tabellenbetrag(gruppe, "12_17")
        assert betrag == pytest.approx(649.0)


# ── Kindergeld deduction ───────────────────────────────────────────────────────
class TestKindergeld:
    def test_minderjaehrig_50_prozent(self):
        """50% of 255€ = 127.50€ for minors."""
        assert berechne_kindergeld_abzug("0_5") == pytest.approx(127.5)
        assert berechne_kindergeld_abzug("6_11") == pytest.approx(127.5)
        assert berechne_kindergeld_abzug("12_17") == pytest.approx(127.5)

    def test_volljahrig_100_prozent(self):
        """100% of 255€ = 255€ for adults."""
        assert berechne_kindergeld_abzug("18_plus") == pytest.approx(255.0)


# ── Selbstbehalt / Mangelfall ──────────────────────────────────────────────────
class TestSelbstbehalt:
    def test_kein_mangelfall(self):
        """Income 2000 - zahlbetrag 300 > Selbstbehalt 1450: no shortage."""
        result = pruefe_selbstbehalt(2000, 300, erwerbstaetig=True)
        assert result["mangelfall"] is False
        assert result["zahlbetrag_angepasst"] == pytest.approx(300.0)

    def test_mangelfall_teilweise(self):
        """Income 1600 - zahlbetrag 300 = 1300, below Selbstbehalt 1450."""
        result = pruefe_selbstbehalt(1600, 300, erwerbstaetig=True)
        assert result["mangelfall"] is True
        assert result["zahlbetrag_angepasst"] == pytest.approx(150.0)

    def test_mangelfall_kein_betrag(self):
        """Income 1400 < Selbstbehalt 1450: nothing available."""
        result = pruefe_selbstbehalt(1400, 300, erwerbstaetig=True)
        assert result["mangelfall"] is True
        assert result["zahlbetrag_angepasst"] == pytest.approx(0.0)

    def test_nicht_erwerbstaetig_selbstbehalt(self):
        """Non-employed Selbstbehalt is 1200€."""
        result = pruefe_selbstbehalt(1500, 200, erwerbstaetig=False)
        assert result["selbstbehalt"] == pytest.approx(1200.0)
        assert result["mangelfall"] is False


# ── Full integration tests ─────────────────────────────────────────────────────
class TestBerechneGesamt:
    def test_basis_szenario(self):
        """
        Scenario: Net 2000€, child age 3, employed, flat 5% deduction.
        Expected:
          - bereingigt = 2000 - 100 = 1900 → Gruppe 1
          - tabellenbetrag = 482.00 (Gruppe 1, 0-5 years)
          - kg_abzug = 127.50
          - zahlbetrag = 482.00 - 127.50 = 354.50
        """
        r = berechne_gesamt({
            "nettoeinkommen": 2000,
            "kind_alter": 3,
            "erwerbstaetig": True,
            "arbeitskosten_pauschal": True,
        })
        assert r["fehler"] is False
        assert r["einkommensgruppe"] == 1
        assert r["tabellenbetrag"] == pytest.approx(482.0)
        assert r["kindergeld_abzug"] == pytest.approx(127.5)
        assert r["zahlbetrag_monatlich"] == pytest.approx(354.5)

    def test_hoehere_einkommensgruppe(self):
        """Scenario: Net 4200€ → 5% flat = 150€ (capped) → bereinigt 4050€ → Gruppe 6 (3701-4100)."""
        r = berechne_gesamt({
            "nettoeinkommen": 4200,
            "kind_alter": 10,
            "erwerbstaetig": True,
        })
        assert r["fehler"] is False
        assert r["einkommensgruppe"] == 6


    def test_mangelfall_erkannt(self):
        """Very low income → Mangelfall."""
        r = berechne_gesamt({
            "nettoeinkommen": 1500,
            "kind_alter": 5,
            "erwerbstaetig": True,
        })
        assert r["fehler"] is False
        assert r["mangelfall"] is True

    def test_ueber_tabelle(self):
        """Income > 9200€ → fehler flag."""
        r = berechne_gesamt({
            "nettoeinkommen": 12000,
            "kind_alter": 8,
            "erwerbstaetig": True,
        })
        assert r["fehler"] is True

    def test_mehrbedarf_addiert(self):
        """Mehrbedarf is added on top of monthly amount."""
        r = berechne_gesamt({
            "nettoeinkommen": 3000,
            "kind_alter": 6,
            "erwerbstaetig": True,
            "mehrbedarf": 150.0,
        })
        assert r["fehler"] is False
        assert r["mehrbedarf"] == pytest.approx(150.0)
        assert r["gesamtbetrag_monatlich"] == pytest.approx(
            r["zahlbetrag_monatlich"] + 150.0
        )

    def test_volljahrig_volle_kindergeld_abzug(self):
        """Adult child (18+): full 255€ Kindergeld deducted."""
        r = berechne_gesamt({
            "nettoeinkommen": 3000,
            "kind_alter": 19,
            "erwerbstaetig": True,
        })
        assert r["fehler"] is False
        assert r["kindergeld_abzug"] == pytest.approx(255.0)

    def test_formatiere_kein_fehler(self):
        """Formatting should not raise for a valid result."""
        r = berechne_gesamt({
            "nettoeinkommen": 2500,
            "kind_alter": 7,
            "erwerbstaetig": True,
        })
        output = formatiere_ergebnis(r)
        assert "GESAMTBETRAG" in output
        assert "EUR" in output

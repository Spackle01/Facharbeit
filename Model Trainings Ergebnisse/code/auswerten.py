"""Erstellt die Graphen und Kennzahlen zum Haupttraining. Trainiert nichts neu.

Start: python code/auswerten.py
Ergebnis: ergebnisse/auswertung/
"""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw


PROJEKT = Path(__file__).resolve().parents[1]
HAUPT = PROJEKT / "ergebnisse" / "haupttraining"
AUSWERTUNG = PROJEKT / "ergebnisse" / "auswertung"


def lade_csv(pfad):
    """Liest eine CSV-Datei als Liste von Zeilen (Woerterbuecher)."""
    with pfad.open(encoding="utf-8") as datei:
        return list(csv.DictReader(datei))


def loss_graph(epochen):
    """Graph 1: der Fehler (Loss) pro Epoche."""
    x = [int(z["epoche"]) for z in epochen]
    y = [float(z["loss_mittelwert"]) for z in epochen]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(x, y, color="#1f77b4", linewidth=2)
    ax.set_title("Fehler (Loss) pro Epoche")
    ax.set_xlabel("Epoche (ein Durchlauf durch alle Trainingsbilder)")
    ax.set_ylabel("Fehler (Loss), kleiner ist besser")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(AUSWERTUNG / "loss_verlauf.png", dpi=150)
    plt.close(fig)


def entwicklung_graph():
    """Graph 2: die gespeicherte 8 in jeder 5. Epoche, nebeneinander mit Beschriftung."""
    ordner = sorted((HAUPT / "epochen").glob("epoche_*"))
    groesse = 112  # 28 Pixel, vierfach vergroessert
    spalten = 8
    zeilen = -(-len(ordner) // spalten)
    rand = 22
    bild = Image.new("RGB", (spalten * groesse, zeilen * (groesse + rand)), "white")
    zeichnen = ImageDraw.Draw(bild)
    for i, pfad in enumerate(ordner):
        x = (i % spalten) * groesse
        y = (i // spalten) * (groesse + rand)
        eine = Image.open(pfad / "8.png").convert("L").resize((groesse, groesse), Image.Resampling.NEAREST)
        bild.paste(eine.convert("RGB"), (x, y))
        zeichnen.text((x + 2, y + groesse + 4), f"Epoche {int(pfad.name[-3:])}", fill="black")
    bild.save(AUSWERTUNG / "entwicklung_8.png")


def trefferquote_graph(zeilen):
    """Graph 3: Trefferquote pro Ziffer. Die gestrichelte Linie zeigt reines Raten (10 %)."""
    ziffern = [int(z["ziffer"]) for z in zeilen]
    werte = [float(z["trefferquote_prozent"]) for z in zeilen]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    balken = ax.bar(ziffern, werte, color="#2ca02c")
    ax.axhline(10, color="grey", linestyle="--", label="reines Raten (10 %)")
    for b, w in zip(balken, werte):
        ax.text(b.get_x() + b.get_width() / 2, w + 1, f"{w:.0f} %", ha="center")
    ax.set_ylim(0, 105)
    ax.set_xticks(ziffern)
    ax.set_title("Trefferquote pro Ziffer (100 erzeugte Bilder je Ziffer)")
    ax.set_xlabel("Gewollte Ziffer")
    ax.set_ylabel("Erkannt in Prozent")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(AUSWERTUNG / "trefferquote_ziffern.png", dpi=150)
    plt.close(fig)


def kennzahlen(epochen, zeilen):
    """Schreibt die wichtigsten Zahlen in eine Textdatei."""
    erste = epochen[0]
    letzte = epochen[-1]
    gesamt = sum(int(z["richtig_erkannt"]) for z in zeilen)
    erzeugt = sum(int(z["erzeugt"]) for z in zeilen)
    acht = next(z for z in zeilen if z["ziffer"] == "8")
    with (AUSWERTUNG / "kennzahlen.txt").open("w", encoding="utf-8") as datei:
        datei.write("KENNZAHLEN HAUPTTRAINING (Ziffer 8)\n\n")
        datei.write(f"Epochen: {letzte['epoche']}\n")
        datei.write(f"Trainingsschritte: {letzte['schritte']}\n")
        datei.write(f"Dauer: {float(letzte['dauer_s']):.0f} Sekunden\n")
        datei.write(f"Loss in Epoche 1: {float(erste['loss_mittelwert']):.4f}\n")
        datei.write(f"Loss in letzter Epoche: {float(letzte['loss_mittelwert']):.4f}\n")
        datei.write(f"Trefferquote gesamt: {100 * gesamt / erzeugt:.1f} % ({gesamt} von {erzeugt} Bildern)\n")
        datei.write(f"Trefferquote Ziffer 8: {float(acht['trefferquote_prozent']):.1f} %\n")
        for zeile in (HAUPT / "trefferquote.txt").read_text(encoding="utf-8").splitlines():
            if zeile.startswith("Pruefnetz"):
                datei.write(zeile + "\n")


def main():
    AUSWERTUNG.mkdir(parents=True, exist_ok=True)
    epochen = lade_csv(HAUPT / "epochen.csv")
    zeilen = lade_csv(HAUPT / "trefferquote.csv")
    loss_graph(epochen)
    entwicklung_graph()
    trefferquote_graph(zeilen)
    kennzahlen(epochen, zeilen)
    print(f"Fertig: {AUSWERTUNG}")


if __name__ == "__main__":
    main()

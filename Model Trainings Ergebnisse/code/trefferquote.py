"""Trefferquote: Erkennt ein Pruefnetz die erzeugten Ziffern als die gewollte Ziffer?

Das Pruefnetz wird einmal auf echten MNIST-Ziffern trainiert (ergebnisse/klassifikator/).
Danach werden pro Ziffer 100 Bilder mit dem Haupttraining erzeugt und geprueft.
Start: python code/trefferquote.py
"""

import csv

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, utils

from train import DATEN, ERGEBNISSE, UNetMitZiffer, erzeugen, zeitplan


HAUPT = ERGEBNISSE / "haupttraining"
PRUEFNETZ = ERGEBNISSE / "klassifikator" / "modell.pt"
ANZAHL = 100  # Bilder pro Ziffer

TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)),
])


class Pruefnetz(nn.Module):
    """Kleines Netz: sagt die Ziffer auf einem Bild voraus."""

    def __init__(self):
        super().__init__()
        self.netz = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128), nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, bild):
        return self.netz(bild)


def lade_pruefnetz(geraet):
    """Laedt das Pruefnetz. Gibt es noch keins, wird es 3 Epochen auf echten Ziffern trainiert."""
    netz = Pruefnetz().to(geraet)
    if PRUEFNETZ.exists():
        netz.load_state_dict(torch.load(PRUEFNETZ, map_location=geraet))
        return netz

    daten = datasets.MNIST(DATEN, train=True, download=True, transform=TRANSFORM)
    loader = DataLoader(daten, batch_size=128, shuffle=True)
    optimierer = torch.optim.Adam(netz.parameters(), lr=0.001)
    for epoche in range(3):
        for bilder, ziffern in loader:
            loss = nn.functional.cross_entropy(netz(bilder.to(geraet)), ziffern.to(geraet))
            optimierer.zero_grad()
            loss.backward()
            optimierer.step()
        print(f"Pruefnetz Epoche {epoche + 1} fertig", flush=True)
    PRUEFNETZ.parent.mkdir(parents=True, exist_ok=True)
    torch.save(netz.state_dict(), PRUEFNETZ)
    return netz


def genauigkeit_echte_ziffern(pruefnetz, geraet):
    """Wie gut erkennt das Pruefnetz echte Test-Ziffern? Das ist der Vergleichswert."""
    test = datasets.MNIST(DATEN, train=False, download=True, transform=TRANSFORM)
    loader = DataLoader(test, batch_size=1000)
    richtig = 0
    with torch.no_grad():
        for bilder, ziffern in loader:
            vorhersage = pruefnetz(bilder.to(geraet)).argmax(dim=1).cpu()
            richtig += (vorhersage == ziffern).sum().item()
    return richtig / len(test)


def main():
    geraet = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if geraet.type != "cuda":
        raise RuntimeError("Dieses Programm braucht die RTX mit CUDA.")

    pruefnetz = lade_pruefnetz(geraet)
    pruefnetz.eval()
    genau = genauigkeit_echte_ziffern(pruefnetz, geraet)

    netz = UNetMitZiffer().to(geraet)
    netz.load_state_dict(torch.load(HAUPT / "modell.pt", map_location=geraet))
    beta, _ = zeitplan()

    # 100 Bilder pro Ziffer, alle mit demselben Startrauschen (Seed 42).
    ziffern = torch.arange(10, device=geraet).repeat_interleave(ANZAHL)
    zufall = torch.Generator(device=geraet).manual_seed(42)
    bilder = erzeugen(netz, ziffern, zufall, beta.to(geraet))
    with torch.no_grad():
        vorhersage = pruefnetz(bilder).argmax(dim=1)
    treffer = vorhersage == ziffern

    zeilen = []
    for d in range(10):
        erkannt = treffer[ziffern == d].sum().item()
        zeilen.append([d, ANZAHL, erkannt, round(100 * erkannt / ANZAHL, 1)])
    gesamt = treffer.sum().item()

    with (HAUPT / "trefferquote.csv").open("w", newline="", encoding="utf-8") as datei:
        schreiber = csv.writer(datei)
        schreiber.writerow(["ziffer", "erzeugt", "richtig_erkannt", "trefferquote_prozent"])
        schreiber.writerows(zeilen)

    # Zehn Beispiele pro Ziffer, eine Zeile pro Ziffer.
    beispiele = bilder.view(10, ANZAHL, 1, 28, 28)[:, :10].reshape(-1, 1, 28, 28)
    utils.save_image((beispiele + 1) / 2, HAUPT / "trefferquote_beispiele.png", nrow=10, padding=2)

    with (HAUPT / "trefferquote.txt").open("w", encoding="utf-8") as datei:
        datei.write("Modell: ergebnisse/haupttraining/modell.pt\n")
        datei.write(f"Erzeugt: {ANZAHL} Bilder pro Ziffer, insgesamt {len(ziffern)}\n")
        datei.write(f"Pruefnetz auf echten Test-Ziffern: {100 * genau:.2f} %\n")
        datei.write(f"Trefferquote gesamt: {100 * gesamt / len(ziffern):.1f} %\n")
        datei.write(f"Trefferquote Ziffer 8: {zeilen[8][3]:.1f} %\n")
        datei.write("Hinweis: Das Pruefnetz erkennt auch unklare Bilder als Ziffer. Deshalb die Beispielbilder ansehen.\n")

    print(f"Pruefnetz auf echten Ziffern: {100 * genau:.2f} %")
    print(f"Trefferquote gesamt: {100 * gesamt / len(ziffern):.1f} %")
    print(f"Trefferquote Ziffer 8: {zeilen[8][3]:.1f} %")
    print(f"Gespeichert in: {HAUPT}")


if __name__ == "__main__":
    main()

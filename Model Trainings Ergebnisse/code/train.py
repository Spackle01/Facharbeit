"""Haupttraining: trainiert ein kleines U-Net auf allen Ziffern 0 bis 9 (MNIST).

Ablauf: Bilder verrauschen, das Netz schaetzt das Rauschen, der Fehler (Loss) wird kleiner.
Die echte Ziffer wird dem Netz als Hinweis mitgegeben. Erzeugt wird danach die 8.
Jede 5. Epoche wird ein Bild der 8 gespeichert. Am Ende werden die Gewichte gespeichert.
Start: python code/train.py
"""

import argparse
import csv
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, utils


PROJEKT = Path(__file__).resolve().parents[1]
DATEN = PROJEKT / "daten" / "MNIST"
ERGEBNISSE = PROJEKT / "ergebnisse"

T = 1000
BETA_START = 0.0001
BETA_END = 0.02
EMB = 64
SPEICHER_INTERVALL = 5


def zeitplan():
    """Beta und alpha_bar fuer die T Zeitpunkte."""
    beta = torch.linspace(BETA_START, BETA_END, T)
    alpha_bar = torch.cumprod(1.0 - beta, dim=0)
    return beta, alpha_bar


class Block(nn.Module):
    """Zwei Faltungen. Der Zusatzwert (Zeit + Ziffer) wird in der Mitte dazugezaehlt."""

    def __init__(self, ein, aus):
        super().__init__()
        self.faltung1 = nn.Conv2d(ein, aus, 3, padding=1)
        self.zusatz = nn.Linear(EMB, aus)
        self.faltung2 = nn.Conv2d(aus, aus, 3, padding=1)

    def forward(self, x, emb):
        x = torch.relu(self.faltung1(x))
        x = x + self.zusatz(emb)[:, :, None, None]
        return torch.relu(self.faltung2(x))


class UNetMitZiffer(nn.Module):
    """Kleines U-Net: 28x28 -> 14x14 -> 7x7 und wieder zurueck auf 28x28."""

    def __init__(self):
        super().__init__()
        self.zeit = nn.Sequential(nn.Linear(1, EMB), nn.ReLU(), nn.Linear(EMB, EMB))
        self.ziffer = nn.Embedding(10, EMB)
        self.links1 = Block(1, 32)
        self.runter1 = nn.Conv2d(32, 32, 4, stride=2, padding=1)
        self.links2 = Block(32, 64)
        self.runter2 = nn.Conv2d(64, 64, 4, stride=2, padding=1)
        self.mitte = Block(64, 128)
        self.hoch2 = nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1)
        self.rechts2 = Block(128, 64)
        self.hoch1 = nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1)
        self.rechts1 = Block(64, 32)
        self.ausgang = nn.Conv2d(32, 1, 1)

    def forward(self, bild, zeit, ziffer):
        emb = self.zeit(zeit.float().view(-1, 1) / T) + self.ziffer(ziffer)
        h1 = self.links1(bild, emb)
        h2 = self.links2(self.runter1(h1), emb)
        m = self.mitte(self.runter2(h2), emb)
        r2 = self.rechts2(torch.cat([self.hoch2(m), h2], dim=1), emb)
        r1 = self.rechts1(torch.cat([self.hoch1(r2), h1], dim=1), emb)
        return self.ausgang(r1)


def verrauschen(bilder, alpha_bar):
    """Bilder mit zufaelligem Rauschen zu zufaelligen Zeitpunkten vorbereiten."""
    zeit = torch.randint(0, T, (bilder.shape[0],), device=bilder.device)
    rauschen = torch.randn_like(bilder)
    ab = alpha_bar[zeit].view(-1, 1, 1, 1)
    verrauscht = ab.sqrt() * bilder + (1.0 - ab).sqrt() * rauschen
    return verrauscht, zeit, rauschen


@torch.no_grad()
def erzeugen(modell, ziffern, zufall, beta):
    """Macht aus reinem Rauschen ein Bild pro Ziffer. Rueckwaerts vom letzten Zeitpunkt bis 0."""
    alpha = 1.0 - beta
    alpha_bar = torch.cumprod(alpha, dim=0)
    bild = torch.randn(len(ziffern), 1, 28, 28, generator=zufall, device=beta.device)
    for schritt in reversed(range(len(beta))):
        zeit = torch.full((len(ziffern),), schritt, device=beta.device, dtype=torch.long)
        vorhersage = modell(bild, zeit, ziffern)
        mittel = (bild - beta[schritt] / (1.0 - alpha_bar[schritt]).sqrt() * vorhersage) / alpha[schritt].sqrt()
        if schritt > 0:
            bild = mittel + beta[schritt].sqrt() * torch.randn(bild.shape, generator=zufall, device=beta.device)
        else:
            bild = mittel
    return bild.clamp(-1.0, 1.0)


def acht(modell, beta, geraet):
    """Eine 8 mit immer gleichem Startrauschen (Seed 42), damit die Bilder vergleichbar sind."""
    zufall = torch.Generator(device=geraet).manual_seed(42)
    return erzeugen(modell, torch.tensor([8], device=geraet), zufall, beta)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochen", type=int, default=200)
    parser.add_argument("--lernrate", type=float, default=0.0002)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--name", default="haupttraining")
    args = parser.parse_args()
    if args.epochen < 1:
        parser.error("Epochen muessen mindestens 1 sein")

    torch.manual_seed(42)
    geraet = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if geraet.type != "cuda":
        raise RuntimeError("Dieses Training braucht die RTX mit CUDA.")
    print(f"Geraet: {geraet} | {torch.cuda.get_device_name(0)}", flush=True)

    name = args.name.replace("\\", "/").split("/")[-1]
    if not name or name in {".", ".."}:
        raise ValueError("Der Name muss ein Ordnername sein.")
    ausgabe = ERGEBNISSE / name
    if ausgabe.exists():
        raise FileExistsError(f"Der Ergebnisordner existiert schon: {ausgabe}")
    epochen_ordner = ausgabe / "epochen"
    epochen_ordner.mkdir(parents=True)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])
    daten = datasets.MNIST(DATEN, train=True, download=True, transform=transform)
    loader = DataLoader(daten, batch_size=args.batch, shuffle=True, num_workers=0)
    beta, alpha_bar = zeitplan()
    beta = beta.to(geraet)
    alpha_bar = alpha_bar.to(geraet)
    modell = UNetMitZiffer().to(geraet)
    optimierer = torch.optim.Adam(modell.parameters(), lr=args.lernrate)
    loss_funktion = nn.MSELoss()

    start = time.time()
    schritt = 0
    epochen_zeilen = []
    gespeicherte_epochen = []
    with (ausgabe / "verlauf.csv").open("w", newline="", encoding="utf-8") as datei:
        schreiber = csv.writer(datei)
        schreiber.writerow(["schritt", "epoche", "loss", "sekunden"])

        for epoche in range(1, args.epochen + 1):
            summe_loss = 0.0
            anzahl_loss = 0
            for bilder, ziffern in loader:
                bilder = bilder.to(geraet)
                ziffern = ziffern.to(geraet)
                verrauscht, zeit, echtes_rauschen = verrauschen(bilder, alpha_bar)
                vorhersage = modell(verrauscht, zeit, ziffern)
                loss = loss_funktion(vorhersage, echtes_rauschen)

                optimierer.zero_grad()
                loss.backward()
                optimierer.step()

                wert = round(loss.item(), 6)
                schreiber.writerow([schritt, epoche, wert, round(time.time() - start, 2)])
                summe_loss += wert
                anzahl_loss += 1
                schritt += 1
                if schritt % 500 == 0:
                    print(f"Schritt {schritt} | Epoche {epoche} | Loss {wert:.4f}", flush=True)

            # Nur jede 5. Epoche ein Bild der 8 speichern.
            if epoche % SPEICHER_INTERVALL == 0 or epoche == args.epochen:
                epochen_pfad = epochen_ordner / f"epoche_{epoche:03d}"
                epochen_pfad.mkdir()
                bild = acht(modell, beta, geraet)
                utils.save_image((bild + 1) / 2, epochen_pfad / "8.png")
                gespeicherte_epochen.append(epoche)
            epochen_zeilen.append({
                "epoche": epoche,
                "schritte": schritt,
                "loss_mittelwert": summe_loss / anzahl_loss,
                "dauer_s": time.time() - start,
            })
            status = "8 gespeichert" if epoche in gespeicherte_epochen else "trainiert"
            print(f"Epoche {epoche:03d} | Loss {summe_loss / anzahl_loss:.6f} | {status}", flush=True)

    with (ausgabe / "epochen.csv").open("w", newline="", encoding="utf-8") as datei:
        felder = ["epoche", "schritte", "loss_mittelwert", "dauer_s"]
        schreiber = csv.DictWriter(datei, fieldnames=felder)
        schreiber.writeheader()
        schreiber.writerows(epochen_zeilen)

    torch.save(modell.state_dict(), ausgabe / "modell.pt")
    bild = acht(modell, beta, geraet)
    utils.save_image((bild + 1) / 2, ausgabe / "8.png")

    letzte = [zeile["loss_mittelwert"] for zeile in epochen_zeilen[-min(10, len(epochen_zeilen)):]]
    with (ausgabe / "einstellungen.txt").open("w", encoding="utf-8") as datei:
        datei.write(f"Geraet: {geraet}\nGPU: {torch.cuda.get_device_name(0)}\n")
        datei.write(f"Modell: U-Net\nZiffer: 8\nEpochen: {args.epochen}\nBatch: {args.batch}\nLernrate: {args.lernrate}\n")
        datei.write(f"T: {T}\nBeta: {BETA_START}-{BETA_END}\n")
        datei.write(f"Speicher-Intervall: {SPEICHER_INTERVALL} Epochen\n")
        datei.write(f"Schritte: {schritt}\nDauer: {time.time() - start:.1f}s\n")
        datei.write(f"Loss-Mittelwert letzte 10 Epochen: {sum(letzte) / len(letzte):.6f}\n")

    print(f"Fertig: {ausgabe}", flush=True)


if __name__ == "__main__":
    main()

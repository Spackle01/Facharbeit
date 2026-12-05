HIER LIEGT DER CODE

Das Modell soll aus Rauschen handgeschriebene Ziffern machen. Es lernt alle Ziffern 0 bis 9.
Zum Erzeugen wird ihm die Ziffer mitgegeben, hier die 8.

DIE DATEIEN

train.py
Trainiert das Hauptmodell mit echten MNIST-Ziffern.
Start: python code/train.py
Ergebnis: ergebnisse/haupttraining/
- modell.pt: die gelernten Gewichte (die Zahlen des Modells)
- verlauf.csv: Fehler (Loss) für jeden Trainingsschritt
- epochen.csv: Fehler und Dauer pro Epoche
- einstellungen.txt: alle Einstellungen
- epochen/: alle 5 Epochen ein Bild der 8
- 8.png: die 8 am Ende

trefferquote.py
Erzeugt 100 Bilder pro Ziffer und prüft sie mit einem Prüfnetz.
Das Prüfnetz lernt einmal auf echten Ziffern (ergebnisse/klassifikator/).
Start: python code/trefferquote.py
Ergebnis: ergebnisse/haupttraining/trefferquote.txt, trefferquote.csv und trefferquote_beispiele.png

auswerten.py
Erstellt die Graphen und die Kennzahlen. Es wird nichts neu trainiert.
Start: python code/auswerten.py
Ergebnis: ergebnisse/auswertung/

requirements.txt
Die Liste der Programme, die Python braucht.
Für die Graphen werden matplotlib und Pillow gebraucht.

README.txt
Diese Datei.

WICHTIG
Die Programme finden ihre Ordner selbst. Sie können von einem anderen Ordner aus gestartet werden.
Ein vorhandener Ergebnisordner wird nicht überschrieben.
Die Reihenfolge: erst train.py, dann trefferquote.py, dann auswerten.py.

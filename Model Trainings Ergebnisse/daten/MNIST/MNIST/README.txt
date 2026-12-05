HIER IST DER MNIST-DATENSATZ

Die ausführliche Erklärung steht in raw/README.txt.
Dort steht auch ein einfaches Zahlenbeispiel.

KURZ ERKLÄRT

Die Dateien enthalten Bilder als Zahlen.
Ein Ziffernbild hat 28 mal 28 Punkte.
Das sind 784 Helligkeitswerte.
0 ist schwarz, 255 ist weiß.

raw/
Enthält die eigentlichen Datendateien.

train-images-idx3-ubyte
60.000 Ziffern zum Lernen.

train-labels-idx1-ubyte
Die richtigen Antworten zu den Lernbildern.

t10k-images-idx3-ubyte
10.000 Ziffern zum Testen.

t10k-labels-idx1-ubyte
Die richtigen Antworten zu den Testbildern.

idx bedeutet Index: Jede Zahl hat ihren festen Platz.
ubyte bedeutet: Jede Zahl reicht von 0 bis 255.
.gz bedeutet: Die Datei ist gepackt.

Das Programm liest diese Dateien automatisch.

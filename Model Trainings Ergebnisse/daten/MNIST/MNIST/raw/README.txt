WARUM SIND HIER KEINE NORMALEN BILDER?

Die Dateien enthalten trotzdem Bilder.
Sie sind nur nicht als JPG oder PNG gespeichert.
Stattdessen stehen darin Zahlen.
Das Programm macht daraus später ein Bild.

Ein Ziffernbild ist ein kleines Quadrat aus 28 mal 28 Pixeln.
28 mal 28 sind 784 Punkte.
Jeder Punkt bekommt eine Zahl als Helligkeit.

BEISPIEL FÜR EIN KLEINES BILD

So könnte ein sehr einfaches Muster aussehen:

0 0 0 0 0
0 1 1 1 0
0 0 0 1 0
0 0 1 0 0
0 0 0 0 0

0 bedeutet schwarz.
1 bedeutet weiß.
Die Zahlen sind hier nur ein stark vereinfachtes Beispiel.

Die echten MNIST-Bilder sind größer.
Sie haben 784 Punkte mit Werten von 0 bis 255.
0 ist schwarz.
255 ist weiß.
Zum Beispiel ist 128 ein mittleres Grau.

SO WIRD AUS DEN ZAHLEN EIN BILD

1. Das Programm liest 784 Zahlen hintereinander.
2. Daraus macht es 28 Zeilen mit je 28 Zahlen.
3. Jede Zahl wird ein grauer Punkt.
4. Zusammen sieht man eine handgeschriebene Ziffer.

DIE DATEIEN

train-images-idx3-ubyte
Hier sind die 60.000 Ziffern zum Lernen.
Jede Ziffer besteht aus 784 Helligkeitswerten.
Die Datei ist etwa 47 MB groß.

train-labels-idx1-ubyte
Hier steht zu jeder Ziffer die richtige Antwort.
Beispiel: Zum Bild einer 7 gehört die Zahl 7.
Diese Datei ist nur etwa 60 KB groß.

t10k-images-idx3-ubyte
Hier sind die 10.000 Ziffern zum Testen.

t10k-labels-idx1-ubyte
Hier stehen die richtigen Antworten zu den Testbildern.

idx bedeutet Index: Jede Zahl hat ihren festen Platz.
ubyte bedeutet: Jede Zahl passt in ein Byte, also von 0 bis 255.

WAS IST DAS .gz?

Die Dateien mit .gz sind gepackte Versionen.
Sie brauchen weniger Platz.
Das Programm kann sie selbst auspacken.

MUSS ICH DIE DATEIEN SELBST ÖFFNEN?

Nein. Das Programm liest sie automatisch.
Wenn du die Bilder sehen willst, öffne ergebnisse/haupttraining/trefferquote_beispiele.png.
Dort siehst du 10 erzeugte Bilder pro Ziffer.

HIER LIEGEN ALLE ERGEBNISSE

haupttraining/
Das Hauptmodell: U-Net, 200 Epochen, trainiert auf alle Ziffern 0 bis 9. Erzeugt wird die 8.
- modell.pt: die gelernten Gewichte
- 8.png: eine 8 vom fertigen Modell
- verlauf.csv und epochen.csv: die Messwerte
- einstellungen.txt: Einstellungen und Dauer
- epochen/: alle 5 Epochen ein Bild der 8
- trefferquote.txt, trefferquote.csv, trefferquote_beispiele.png: die Trefferquote

auswertung/
Graphen und Kennzahlen zum Hauptmodell.
- kennzahlen.txt: die wichtigsten Zahlen
- loss_verlauf.png: Fehler pro Epoche
- trefferquote_ziffern.png: Trefferquote pro Ziffer
- entwicklung_8.png: die 8 in jeder 5. Epoche

klassifikator/
Ein kleines Prüfnetz, das echte Ziffern erkennt. Es misst die Trefferquote und wird nur einmal trainiert.

WICHTIG
Der Loss allein beweist keine gute Bildqualität. Deshalb wird die Trefferquote gemessen.
entwicklung_8.png zeigt nur eine 8 mit festem Startrauschen. Das ist eine Einzelprobe, kein Maß.
Die Trefferquote ist nur für den Endstand (Epoche 200) gemessen.

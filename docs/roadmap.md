# DENISE Black Edition — Integrations-Roadmap

**Stand:** 2026-12-09 · **Basis:** `modernization@8408dc2` · **Status:** aus dem
Projekt-Audit vom 21.11.2026; die Owner-Entscheidungen E-1 bis E-17 sind vom
21. bis 23.11.2026 getroffen (Abschnitt 9). Veröffentlicht mit PR #114; nach einem
externen Architektur-Audit vom selben Tag präzisiert (Abschnitt 10).
Dieses Dokument gibt Orientierung. Es erteilt keine Ausführungs-, Commit- oder
Publikationsfreigabe und ändert keinen bestehenden Scientific Contract, HOLD
oder Content Lock ([AGENTS.md](../AGENTS.md) gilt unverändert).

Es ersetzt als Planungsdokument die Abschnitte „Current high-level roadmap" im
[Ledger](modernization_status.md) und die Planungsteile der
[M9L-Roadmap](m9l_modern_elastic_fd8_roadmap.md). Beide bleiben als historische
Evidenz erhalten.

## 1. Ziel

Eine **als Gesamtprogramm benutzbare** moderne (visko-)elastische
PSV-/SH-FWI mit Reflexions-FWI und RTM: ein `denise`-Binary, gesteuert wie
Köhns Original über Parameterdatei und Workflow-Datei, lauffähig auf Laptop,
Rechner4 (GPU) und Cluster, und nach jedem Integrationsschritt an denselben
realistischen Benchmarks gegen Köhns Original gemessen.

Maßstab für Fortschritt ist ab jetzt: **Was kann das veröffentlichte Programm
auf der Benchmark-Leiter (Abschnitt 4)?** Private Kandidaten, Referenzen und
Berichte zählen erst, wenn sie dort ankommen.

## 2. Audit: Stand am 21.11.2026

### 2.1 Was das veröffentlichte Programm kann

| Strang | Im Programm benutzbar | Was für einen Köhn-artigen Workflow fehlt |
|---|---|---|
| Legacy-Workflow (Köhn) | Elastische PSV/AC/VTI/TTI/SH-FWI mit Mehrschuss, Frequenzstufen, L-BFGS/PCG, STF. Forward und FWI (`INVMAT1=3`) lokal bitgleich zu Köhn `b07d81d`. | Bekannte Schwächen des Originals (approximierte Gradienten, CPML-Guard). |
| Exakte visko-SH-FWI (M6.3c, PR #107/#108/#110) | Mehrschuss, MPI, freie Oberfläche, CPML, physikalisches Q, Klassenskalierung, Beleuchtungs-Vorkonditionierer. L-BFGS als PR #112 offen. | `TIME_FILT`, `TIMEWIN`, `INV_STF`, `OFFSET_MUTE`, `NORMALIZE` werden abgewiesen. Damit keine Frequenzstufen, keine Zeitfenster, keine Quellsignalschätzung. Ganze Vorwärtsgeschichte im RAM. |
| Exakte visko-PSV-FWI (M7/M8, CUDA) | Exakte Gradienten für Vp/Vs/ρ/Qp/Qs, MPI-verteilt, eine GPU (lokal 24-fach gegenüber einem CPU-Kern). | Nur **eine Quelle**, FD4, L=1, keine freie Oberfläche, kein Filter, kein STF, nur Steepest Descent. Jede andere visko-PSV-FWI bricht kontrolliert ab. Eine visko-PSV-FWI wie bei Köhn ist im Programm derzeit **nicht** ausführbar. |
| Moderner elastischer PSV-Born-Operator (M9, FD4) | J/Jᵀ, Checkpoint-Replay, MPI, freie Oberfläche, eingeschränktes Fluid, CUDA; Rohmigration `MODE=2`; Marmousi-II-Kampagne mit 100 Schüssen. | Nur rohes Jᵀ-Bild: keine Beleuchtungskompensation, keine LSRTM, keine FWI auf diesem Operator. |
| FD8 | Taylor8-Forward für homogenen Festkörper (PR #103). | Alles außer Forward. |

### 2.2 Was nur privat existiert

| Strang | Ort | Stand | Bewertung |
|---|---|---|---|
| Holberg8/PHYSICAL01 mit Fluid/Festkörper-Kontakt (K1/A2), CPU und CUDA | `F:`, Rechner4 | Marmousi-II, 5+2 Schüsse, 2,5→5 Hz, L-BFGS. Mit A2-Randabschluss sinkt der tiefe Vs-Fehler nach 60 Updates um 10,6 % (K1: 1,1 %). Legacy bleibt bei gleicher Iterationszahl vergleichbar oder besser. | **Anwendungsnah und wertvoll**, aber dritte Operatorfamilie außerhalb des Repos. Seit 15.11. ohne Fortsetzung. |
| Taylor8-M9L-Linie (J/Jᵀ, GN/LSQR, REAL-0x, RTM Case 3, T1a) | `F:`, Dropbox, Worktree `t1a-fd8-born-private` | J/Jᵀ auf Kleinstgittern qualifiziert, R1-GN-Schritte auf 4 Schüssen, Case 3 nach mehrtägiger Referenzkette PASS, T1a S1/S2 PASS (gestaged). | **Abgedriftet.** Seit Ende Oktober überwiegend Speicher-, Präzisions- und Einschließungsnachweise auf 9×9 bis 49×49. Kein Anwendungsergebnis. |
| Reflexions-FWI: Python-SH-Prototyp (FD2, Variable Projection, 38 Tests) | Worktree `heuristic-shaw-e5e226` | Born, Jᵀ, Tomographie-Kernel, LSRTM, VP-Schleife funktionsfähig. Codex fand zwei echte Fehler (W statt W² im inneren Bildsolver, 0/0-Pfad). | Guter Start, nie auf einem Testmodell als Inversion ausgewertet. |
| Reflexions-FWI: Codex RFWI-C-FD4 | `F:\…\DENISE-Benchmark\rfwi-c-fd4-*`, rund 50 Berichte in drei Tagen | 73×81-Träger. Rohwellenbank fertig, Gradientenreferenz **INCOMPLETE**, Kandidatenvergleich **HOLD**. Zuletzt Unsicherheitszerlegung, Replay-Profile und ein CPU-Wächter. | **Abgedriftet.** Nach drei Tagen kein einziges RFWI-Update. Die Arbeit zertifiziert eine Referenz auf 10⁻¹³, bevor die Methode einmal gelaufen ist. |
| SH-Praxis | Rechner4, Dropbox | LVZ-Pilot r2→r5: Datenfit −90 %, Modell in der Tiefe kaum verbessert, Diagnose „optimiererbegrenzt" → L-BFGS. synth-A-Hohlraum: 5 von 79 Wahrheitsschüssen. | **Auf Kurs.** |
| Kernel-Performance, SH-Replay-Speicher | Worktree `heuristic-shaw-e5e226` | visko-PSV-Forward bis 2,1-fach bei bytegleichen Seismogrammen; SH-Spitzenspeicher 3,6 GB → 112 MB. | Fertige Prototypen, nicht integriert. |

### 2.3 Antwort auf die Leitfrage

- **SH-FWI: ja, zielgerichtet.** Pilot → Diagnose → Codepaket → Merge in je
  einem Tag (PR #108, #110, #112). Das ist das Muster für alle Stränge.
- **Visko-PSV-FWI im Programm: Stillstand seit September.** Der exakte Pfad ist
  korrekt und schnell, aber auf einen Schuss ohne Filter beschränkt. Niemand
  arbeitet an seiner Erweiterung. Das ist die größte Lücke zum Ziel.
- **Elastische PSV (PHYSICAL01/A2/CUDA): echter Anwendungsfortschritt, aber
  am Programm vorbei.**
- **Taylor8/M9L und Codex-RFWI: in Testumgebungen verstrickt.** Der Aufwand
  fließt in Nachweisschärfe auf Spielzeuggittern, nicht in Fähigkeiten.
- **RTM: Fundament vorhanden (M9), Abbildungsqualität seit A2.5 nicht
  weiterentwickelt.** Die privaten LSRTM-Versuche vom Oktober zeigten Nutzen
  und wurden nicht übernommen.

Strukturelle Ursachen:

1. **Fünf Operatorfamilien** (Legacy-SSG, M9-FD4, Taylor8, Holberg8/PHYSICAL01,
   Python-SH-Träger). Jede hat eigene Adjungierte, Tests und Beweisketten.
2. **Kein Integrationsziel pro Paket.** Pakete enden mit einem Bericht statt
   mit einer Programmfähigkeit.
3. **Nachweisaufwand ohne Verhältnis zum Risiko.** Explorative Versuche
   durchlaufen Verträge, Permits, Ledger und unabhängige Reviews je Teilschritt.
   Die Forschungsprioritäten vom 25.10. und die Lockerung vom 19.11. wirken im
   Codex-Strang nicht.
4. **Der tatsächliche Stand steht nicht im Repo.** Forschungsjournal und
   Forschungsprioritäten liegen unversioniert nur auf `F:`. Die Repo-Dokumente
   stehen auf dem 21.10.

## 3. Leitplanken

1. **Programm zuerst.** Jedes Arbeitspaket nennt vorab die Fähigkeit, die
   danach per Parameterdatei im `denise`-Binary wählbar ist, und die Stufe der
   Benchmark-Leiter, auf der sie gezeigt wird.
2. **Höchstens drei Implementierungsstränge gleichzeitig** (einer SH, einer
   PSV-FWI, einer Abbildung auf dem M9-Born-Operator), dazu höchstens eine
   Forschungs-Sandbox (E-21; bis 30.11. galten zwei Stränge).
3. **Sandbox mit Frist.** Eine Sandbox-Frage läuft höchstens eine Woche.
   Danach: integrieren, parken oder verwerfen. Sandbox-Arbeit braucht Notiz und
   SHA, keine Verträge, Permits, Ledger oder Einzelreviews.
4. **Angemessene Prüfung für Integration.** Punktprodukttest (J/Jᵀ),
   Gradient gegen zentrale Differenzen, Regression gegen den vorherigen Stand,
   Ergebnis auf der Benchmark-Leiter, ein unabhängiger Review des Diffs.
   Intervall-Einschließungen und Nachweise unterhalb der FP32-Auflösung sind
   kein Integrationskriterium. Die Prüfungen gelten für den jeweils geänderten
   wissenschaftlichen Pfad. Punktprodukt- und Gradiententest prüfen nur die
   Konsistenz von Forward und Adjoint, nicht die Physik des Forwards: Ändert
   ein Paket Operator, Rand oder Material, kommt genau ein unabhängiger
   physikalischer Referenzfall hinzu (Ankunft/Dispersion, Grenzflächen-
   reflexion, Absorption oder Bildamplitude/-ort), vorab auf höchstens einer
   Seite festgelegt. Reine Workflow-Pakete brauchen das nicht.
5. **Eine Operatorfamilie je Aufgabe.** Nichtlineare FWI: der
   Velocity-Stress-Kern des Programms mit exaktem Adjoint (SH und PSV, CPU-MPI
   und CUDA). Linearisierte Aufgaben (RTM, LSRTM, RFWI-Innenproblem): der
   M9-Born-Operator. FD8, A2-Kontakt und Taylor/Holberg werden Optionen dieser
   Kerne, keine eigenen Programme. Weitere Lösungswege können später
   hinzukommen; zunächst genügt ein Weg je FWI/RTM (E-1). Der Codevergleich
   K-6 (21.11.2026) hat die Wahl des Velocity-Stress-Kerns als Träger der
   nichtlinearen FWI bestätigt: Der private Holberg8/A2-Pfad ist eine
   elastische Erweiterung des M9-Born-Operators, kein zweiter FWI-Kern. FD8
   und der Wasserkontakt kommen über einen begrenzten Umbau in den
   Programmkern (Strang PSV, E-9).
6. **Legacy bleibt Vergleichsbasis**, wird nicht gelöscht und nicht verändert.

## 4. Benchmark-Leiter

Feste Eingaben, nach jedem Integrationsstand unverändert gerechnet, jeweils
gegen Köhn `b07d81d` und gegen den vorherigen Stand. Kennzahlen: Datenmisfit
(Training/Heldout), Modellfehler gesamt und nach Tiefe, Laufzeit, Speicher.

| Stufe | Fall | Vorhanden |
|---|---|---|
| B1 | SH, LVZ-Pilotmodell (Freeze r6) | Eingaben, Legacy- und Modern-Läufe. **Erste Zahl (r6, 21.11., Stand `67dd7ae`):** Vs-Modellfehler relativ zum Start nach 60 Iterationen 0,53–0,57 mit L-BFGS gegen 0,82–0,83 mit steilstem Abstieg; Fehler in der Lockerungszone 0,23–0,25 gegen 0,57. Eine Frequenzstufe. **Mehrstufig (r7, 22.11., Stand `4ca93d7`):** zwei gefilterte Stufen und eine Vollbandstufe zu je 20 Iterationen, ohne und mit Pickfenster. Vs-Modellfehler 0,58 und 0,60 (r6: 0,57). Das vorab festgelegte Nicht-Verschlechterungs-Kriterium gegen r6 ist am Q-Fehler **verfehlt** (0,39 und 0,29 bei Schwelle 0,24); alle Kriterien zur Korrektheit von Filter, Fenster, Mute und Reload sind erfüllt. In B1 startet Q im ausgewerteten Bereich am wahren Wert; der Q-Fehler misst dort nur Übersprechen. **Folgelauf r7b (22.11., gleicher Code):** Q in den gefilterten Stufen nicht aktualisiert, sonst wie r7; alle Kriterien erfüllt, Q-Fehler 0,12 und 0,15 (besser als r6 mit 0,20), Vs-Modellfehler unverändert 0,58 und 0,60. Für S-3 kommt eine Variante mit falschem Start-Q hinzu. |
| B2 | SH, synth-A-Hohlraum (Paper III): 1248×592 Punkte bei 0,1 m, 40 000 Zeitschritte, Topographie mit Deckschicht, 79 Schüsse. Wahrheitsdaten werden mit dem Programm selbst neu erzeugt (die älteren Datensätze sind mit dem heutigen Programm nicht vergleichbar); Q konstant 30 und fest, FD4, Dichte fest auf dem Startwert. | **Vorablauf V0 (26.11., `c76ce8b`, ein Schuss, eine Stufe 20 Hz, 10 Iterationen):** alle technischen Kriterien erfüllt — Misfit −75,8 %, Checkpoint und Neustart bitgleich, 14,7 min je Iteration, 2,4 GiB je Prozess. Aber 64 % der Modelländerung liegen in der Deckschicht über der Topographie, der Vs-Fehler im Festkörper sinkt nur um 0,7 %, am Hohlraum ändert sich nichts. Folge: Update-Maske und Quell-Taper (Paket S-M), davor kein größerer Lauf. **Leiterlauf mit Maske (26./27.11., `9e90fa6`, gleicher Schuss, gleiche Stufe, 10 Iterationen, Kriterien vorab eingefroren, alle erfüllt):** Misfit nach 10 Iterationen 0,081 mit Maske auf der Deckschicht und 0,055 mit Maske und Quell-Taper (V0: 0,80, Start 3,32); Vs-Fehler im Festkörper −4,9 % und −6,8 % (V0: −0,7 %); Änderung in den festgehaltenen Zellen exakt 0. Der Taper verschiebt den Fußabdruck der Quelle an den Taperrand (größte Änderung 301 m/s in 4,7 m Abstand), beseitigt ihn aber nicht. **Nachweisbarkeitstest (Vorwärtsläufe mit und ohne Hohlraum):** Für den verwendeten Schuss, 67 m vom Hohlraum, beträgt dessen Datenanteil 2,5 % des Restfehlers nach V0 — nach der vorab festgelegten Lesart ist keine Abbildung zu erwarten, und es wird keine behauptet. Ein Schuss 31 m über dem Hohlraum sieht ihn etwa zehnmal stärker (4,5 % des Start-Misfits); bei 40 Hz ist der Anteil relativ kleiner als bei 20 Hz. Folge für den nächsten Lauf (V1): Schüsse über dem Hohlraum, mehrere Schüsse; eine Inversion mit einem solchen Schuss ist noch nicht gerechnet. Alle 79 Schüsse nacheinander bräuchten rund 21 Tage auf einem Rechner (Argument für K-8). **V1 (29./30.11., `1fa4159`, fünf Trainingsschüsse über und neben dem Hohlraum, zwei Kontrollschüsse, eine Stufe 20 Hz, 8 Iterationen, Maske und Quell-Taper, Kriterien vorab eingefroren): nicht bestanden.** Erfüllt sind alle technischen Kriterien, der Trainingsmisfit (12,24 → 0,534), der Vs-Fehler im Festkörper (−10,3 %) und um den Hohlraum (−5,9 %); die Kontrollschüsse fallen um 95,5 % und 91,4 %. Verfehlt ist das Lagekriterium: Das gefundene Minimum liegt 5,06 m von der Hohlraum-Mitte (Grenze 5,0 m) und gehört zu einem langsamen Fleck am Ende der langsamen Zone, nicht zum Hohlraum. Der Hintergrund und die beiden Enden der langsamen Zone über dem Hohlraum sind erkennbar, der Hohlraum selbst nicht; der Misfit fiel bis zuletzt. Laufzeit 11,8 h auf einem Rechner. Einordnung der Ownerin: für fünf Schüsse, eine Stufe und acht Iterationen ein gutes Zwischenergebnis; ihre frühere Inversion dieses Falls brauchte über 60 Schüsse und über 40 Stufen (Ersteinsätze, Reflexionen über Offsetbeschränkung, AGC-Zielfunktion, abschließender Tiefpass-Durchgang). Der Datenanteil des Hohlraum-Kerns beträgt bei 20 Hz 0,7–2 % je Schuss, bei 40 Hz 0,2–0,4 %. **Artefakt am rechten Rand (lesende Diagnose, EXPLORATORY):** Die größte Änderung des Laufs (234 m/s) liegt 60 m von der nächsten Quelle an den Empfängern. Der rohe Gradient hat an jeder Empfängerposition eine Spitze; der Beleuchtungs-Vorkonditionierer verstärkt sie am quellfernen Ende 4- bis 7-mal stärker als in der Mitte, weil die Beleuchtung dort am kleinsten ist und sein Empfängerterm die Tiefe ab der Modelloberkante zählt, die Empfänger dort aber 25–33 m darunter liegen. Bis zu 44 % der quadrierten Schrittnorm liegen in x > 100 m (12 % der Fläche). Folge: Paket S-T. **V2 (30.11.–2.12., Paketstand von S-T, Aufbau wie V1, drei Arme: nur Tiefen-Taper, nur Empfänger-Taper, alle drei Schalter; vier Kriterien vorab von der Ownerin festgelegt): kein Arm bestanden.** Erfüllt in allen Armen: Kamm am quellfernen Ende höchstens halb so groß wie in V1 (6,4 / 7,2 / 2,6 m/s gegen 27,3) und Trainingsmisfit nicht schlechter (0,483 / 0,479 / 0,447 gegen 0,534), dazu die technischen Kriterien. Verfehlt in allen Armen: Anteil von x > 100 m an der Schrittnorm je Iteration (Maximum 43,0 / 42,9 / 27,5 % bei einer Grenze von 20 %; V1 44,3 %) und die Lage der größten Modelländerung (175 / 182 / 137 m/s bei x 108–113 m; V1 234 m/s). Das Lagekriterium zum Hohlraum (nur Bericht) bleibt verfehlt. 14 Läufe, 35 h auf einem Rechner. **Nachträgliche Korrektur der Lesart (lesend, 2.12.):** Die breite Änderung am rechten Ende ist überwiegend ein wirklicher Körper. Das wahre Modell hat dort seine stärkste Anomalie außerhalb des Hohlraums (+152 m/s bei x 110 m in 35 m Tiefe); der Lauf mit allen drei Schaltern bildet sie mit nahezu richtiger Stärke ab (96–136 m/s), aber etwa 3 m zu flach, und der Modellfehler in x > 100 m sinkt (−12,7 % gegen −10,5 % in V1). Die Diagnose vom 30.11. („Überhöhung“) traf nur in 31–33 m Tiefe zu. Die beiden verfehlten Kriterien messen deshalb zum Teil echte Struktur und trennen sie nicht vom Artefakt; das Urteil bleibt wie festgelegt, ein besseres Kriterium wäre eine neue Festlegung. Vermutung: einseitige Beleuchtung (alle fünf Trainingsschüsse bei x 25–60 m; die Messung hat 79 Schüsse, 15 davon rechts von x 80 m). Entscheidung der Ownerin (2.12.): Der rechte Rand wird zurückgestellt, bis Inversionen Schüsse über die ganze Auslage nutzen. **K-8 auf B2 (3./4.12., `c458bcf`, 12 Schüsse bei x 4–120 m, Einstellungen des Arms mit allen drei Schaltern aus V2, eine Gruppe mit 4 Prozessen gegen drei Gruppen mit 12 Prozessen auf einem Rechner mit 8 Kernen; zwei Kriterien vorab festgelegt):** Der Lauf mit drei Gruppen erreichte in Iteration 2 seine Zeitgrenze; verglichen ist deshalb Iteration 1, der Lauf mit einer Gruppe wurde danach beendet. Erfüllt: alle 15 Ausgabedateien der Iteration 1 bytegleich. **Verfehlt:** Beschleunigung je Iteration 1,125 statt mindestens 2,0 (13 466 s gegen 11 970 s; Gradient 1,06, Liniensuche und Update 1,20). Vermutete, nicht untersuchte Ursache: Die Speicherbandbreite des Rechners ist schon mit 4 Prozessen nahezu ausgelastet. Auf einem Knoten mit mehr Kernen und Speicherkanälen ist nicht gemessen. Speicher höchstens 2,05 GiB je Prozess, 24,4 GiB mit drei Gruppen. Eine Inversion über mehrere Iterationen mit 12 Schüssen ist damit noch nicht gerechnet. **V3, volle Auslage (6.–8.12., `f49c73b`, 16 Trainingsschüsse bei x 4–120 m, drei Kontrollschüsse, eine Stufe 20 Hz, 8 Iterationen, Einstellungen des Arms mit allen drei Schaltern aus V2, Kriterien vorab eingefroren): formal nicht bestanden.** Verfehlt ist allein das Kriterium zum Kontrollschuss über dem Hohlraum (0,124 gegen eine Grenze von 0,105); 65 % des Überschusses stammen von den vier Empfängern im Abstand bis 1 m von der Quelle. Erfüllt sind alle anderen: Trainingsmisfit 36,84 → 1,252, Modellfehler im Festkörper −20,0 %, rechts von x 100 m −34,1 %, um den Hohlraum −19,4 %; die Tiefe des Körpers am rechten Ende stimmt im Median bis auf 1,1 m (Start 6,7 m) — die volle Auslage behebt den in V2 beschriebenen Tiefenfehler; das Lagekriterium zum Hohlraum ist erstmals erfüllt (2,87 m). 37 h auf einem Rechner, 988 s je Schuss und Iteration; der Misfit fiel bis zuletzt um 15 % je Iteration. **Fortsetzungen bei 20 Hz (V3C auf der CPU, 8.–9.12.; V3D auf einer GPU mit dem Stand von SH-CUDA-01, 10.12.; nur Bericht, Abbruch nach der Stillstandregel der Ownerin vom 7.12.: höhere Frequenz erst, wenn der Misfit über zwei Iterationen um weniger als 1 % fällt):** nach insgesamt 16 Iterationen Misfit 0,497, nach 32 Iterationen 0,302 (0,82 % des Startwerts). Stand nach 32 Iterationen: Modellfehler im Festkörper −27,1 %, rechts −59,3 %, um den Hohlraum −58,5 %; das Minimum liegt 0,37 m vom Hohlraum, die Geschwindigkeit ist dort um 92 % des Medians abgesenkt (nach 16 Iterationen 37 % in 1,54 m Abstand); Körper rechts im Median 0,5 m zu flach; Kontrollschüsse 0,044 / 0,023 / 0,012 (Start 3,06 / 1,69 / 3,32). Die Stillstandregel griff knapp nicht (1,27 % über die letzten zwei Iterationen, letzte Iteration −0,5 %); die Ownerin hat die 20-Hz-Stufe als ausdrückliche Ausnahme für beendet erklärt. Zu beachten: Die Modellfehler im Festkörper und links der Mitte waren bei Iteration 22 am besten und gingen danach leicht zurück (Festkörper −28,9 → −27,1 %), während der Misfit weiter fiel. V3D brauchte 4,2 h (59 s je Schuss und Iteration). **V4, Tiefpass 30 Hz ab dem Stand nach 32 Iterationen (10./11.12., GPU, nur Bericht):** nach der Stillstandregel nach 8 Iterationen beendet. Der Trainingsmisfit bei 30 Hz fällt um 9,1 % (2,919 → 2,653), das Modell ändert sich kaum (höchstens 19 m/s; Fehler je Gebiet innerhalb ±0,2 %, um den Hohlraum 2,4 % schlechter, Absenkung am Minimum 95,7 % am selben Ort). Die Kontrollschüsse bei 20 Hz ändern sich um −1,4 %, +2,8 % und +26,8 %; bei 30 Hz liefert nur einer von dreien einen Wert (−0,26 %), weil die Kontrolle als Inversionslauf mit einer Iteration gemessen wird und die Liniensuche für zwei Schüsse keinen Abstieg fand. Lesart: Die 30-Hz-Stufe passt die Trainingsschüsse an, ohne dass Modell oder Kontrollschüsse erkennbar gewinnen; eine Ursache ist nicht untersucht. Ein Bezugswert des Startmodells bei 30 Hz fehlt. **V5, 29 statt 16 Trainingsschüsse (11./12.12., GPU auf Rechner 4, Programmstand von SH-CUDA-01, nur Bericht):** dieselbe 20-Hz-Stufe vom selben Startmodell, 32 Iterationen ohne Neustart, 13 zusätzliche Schüsse zwischen den bisherigen (rechts von x 105 m kam keiner hinzu), rauschfreie Daten. Stand nach 32 Iterationen, 29 gegen 16 Schüsse (V3D): Modellfehler im Festkörper −22,1 gegen −27,1 %, rechts −53,8 gegen −59,3 %, um den Hohlraum −59,4 gegen −58,5 %; das Minimum liegt 0,28 gegen 0,37 m vom Hohlraum. Kontrollschüsse bei 20 Hz gegenüber V3D: −0,2 %, −4,0 % und +9,2 %. Laufzeit 16,4 h (928 gegen 512 Schuss-Iterationen). Bei etwa gleichem Rechenaufwand (522 gegen 512) sind 16 Schüsse in allen verglichenen Modellmaßen besser. Lesart: Mehr Schüsse allein bringen in diesem Fall kaum Gewinn — der Hohlraum wird geringfügig genauer getroffen, der Festkörper schlechter; der Rückstand liegt vor allem in einer zu schnellen Zone unter dem Hohlraum, deren Ursache nicht belegt ist. Einschränkungen: keine Aussage für verrauschte Daten oder Felddaten; die 16er-Reihe wurde bei Iteration 8 und 16 neu gestartet, V5 lief durch — verglichen sind zwei praktische Abläufe, nicht die Schusszahl allein. Die Ownerin wertet das als wichtigen Befund; V3D bleibt das Bezugsmodell für B2. |
| B3 | PSV, Marmousi-II OBC, 5+2 Schüsse, 2,5/3,5/5 Hz, elastisch und mit Q. Der Fall hat Wasserschicht, freie Oberfläche und FD8 und ist mit dem exakten Pfad erst nach P-3, P-4 und P-5 rechenbar. | Banken, Legacy- und private Modern-Ergebnisse. **P-5 (8.12., Programm aus `48bf81a`, 20-m-Gitter, FD8, freie Oberfläche, Kriterien vorab festgelegt):** Die erste Fassung hielt an der Vorbedingung, weil Daten vom 10-m-Gitter an der Gleitfuge einen Datenboden von etwa 40 % lassen; die zweite Fassung nimmt Daten des Legacy-Programms auf 20 m, Kriterien unverändert. Das Maß für Vorbedingung und K1 wurde nach Sicht auf den Legacy-Arm und vor jeder Ausgabe des neuen Arms von Vs tief auf Vs gesamt umgestellt (Owner-Entscheidung); mit dem alten Maß wäre K1 ebenfalls verfehlt. **K1 verfehlt:** Der neue Pfad verschlechtert Vs (gesamt 13,23 → 13,70 %, tief 11,65 → 13,14 %), der Legacy-Arm verbessert Vs gesamt um 7,1 % (tief −2,1 %). **K2 erfüllt:** Vp gesamt 13,23 → 12,55 %. **K3 erfüllt:** Der Kontrollmisfit sinkt in jeder Stufe (0,75 → 0,49, 0,55 → 0,43, 0,50 → 0,44). K1 vergleicht ganze Werkzeugketten (Legacy mit Tiefenausgleich und 20 L-BFGS-Paaren auf eigenen Daten; neuer Pfad ohne Tiefenausgleich, 5 Paare, etwa 7 % Operatorunterschied) und sagt nichts Isoliertes über den Kontakt. |
| B3-S | PSV, Marmousi-II **ohne Wasserschicht** (E-13): Wasserzeilen abgeschnitten, CPML an allen vier Seiten, FD4, L=1, homogenes Qp = Qs = 80, invertiert werden Vp und Vs, eine gemeinsame Datenbank für beide Programme. PSV-Stufe der Leiter, bis B3 rechenbar ist. Nicht mit früheren Marmousi-Läufen vergleichbar. Lauf nach E-16: Quellen und Empfänger unterhalb der oberen CPML, 5 Trainings- und 2 Kontrollschüsse, 2,5/3,5/5 Hz, je höchstens 25 Iterationen, Kriterien vorab eingefroren. | Kleine Fassung gerechnet (22.11., Kandidat lokal): CPU und CUDA nach acht Schritten bytegleich, Datenmisfit −18 % und −14 %, Modellfehler praktisch unverändert. Der Aufbau war ungeeignet (Quellen und Empfänger in der CPML, 4 Iterationen je Stufe). **Lauf nach E-16 (23.11.):** 75 Iterationen in 153 s auf der GPU; Trainings- und Kontrollmisfit sinken in allen drei Stufen, CPU und GPU bytegleich, Forward gegen Köhn bei gleicher Dämpfung 4e-7 bis 5e-7. Das Kriterium zur Modellverbesserung ist **verfehlt** (Vs im oberen Band −0,18 % statt mindestens −2 %). Im verwendeten Paket ist Vs genau Vp/√3; für P-2 wird eine Fassung mit unabhängigem Vs festgelegt. |
| B3-S2 | PSV, Ausschnitt aus dem elastischen Marmousi2 mit **unabhängigem Vs**, ohne Wasserschicht: 1000×304 Zellen bei 10 m, 6000 Zeitschritte, 5 Trainings- und 2 Kontrollschüsse, 2,5/3,5/5 Hz mit je höchstens 25 Iterationen, fünf Arme (ohne und mit den P-2-Bausteinen, ein Arm nur Vp). Kriterien vorab eingefroren; ein Abbruch gilt als nicht bestanden. | **Gerechnet 25.11. mit dem P-2-Kandidaten: nicht bestanden**, alle fünf Arme in Stufe 1 abgebrochen (siehe P-2). Nach dem fünften externen Audit taugt der Fall als Belastungstest, ist aber als Maß für die Vs-Auflösung nicht qualifiziert. **B3-S2-R1 (28.11., P-2b, Kandidat `2ae372d`, dessen Programmcode unverändert in `1fa4159` eingeht; drei Arme: ohne L-BFGS, mit L-BFGS, nur Vp abweichend; Kriterien R1–R7 unverändert und vorab eingefroren, `STEPMAX` = 12):** Alle Arme liefen vollständig (3 × 25 Iterationen, je gut eine Stunde auf der GPU). **Qualifikation verfehlt:** erfüllt sind sinkender Trainingsmisfit je Stufe, Vp-Fehler im oberen Band −25,6 % (Schwelle −3 %) und 90 % der Vs-Änderung außerhalb der Quellnähe; verfehlt sind der Kontrollmisfit (steigt in der 5-Hz-Stufe, Hinweis auf Überanpassung), der Vs-Fehler im oberen Band (−0,46 % statt mindestens −5 %), die Nicht-Verschlechterung (Vs Mitte +3,7 %, Vs unten +4,7 %, Vp unten +1,6 %) und der Vergleich mit und ohne L-BFGS (ohne ist besser). Übersprechen von Vp auf Vs 24,5 % (Erwartung unter 25 %). **Kontrollfall PSV-VS-RES-01** (2 km × 1 km, homogen, glatte Vs-Anomalie von ±5 % in 500 m Tiefe): die Empfindlichkeitsprüfung vorab ist erfüllt; im Blindlauf sinkt der Vs-Fehler im Anomaliebereich um 75,9 %, die Lage stimmt auf die Zelle, die Amplitude erreicht 84 %, das Übersprechen auf Vp beträgt 9 %. Lesart: Das Programm rekonstruiert Vs, wo die Daten es hergeben und der Start nahe genug liegt; auf B3-S2 ist der Vs-Start mit rund 28 % Fehler für 2,5 Hz vermutlich zu weit entfernt. Das ist eine Vermutung, kein Nachweis. **Sandbox zum Startmodell und zur Schrittweite (29.11., EXPLORATORY, `84c189f`, 9 Gradienten- und 12 Vorwärtsläufe, keine Inversion):** Mit dem Startmodell der Kampagne zeigt die Vs-Suchrichtung in Mitte und Tiefe von der Wahrheit weg; erst wenn der Startfehler auf etwa ein Viertel verkleinert ist, zeigt sie dort schwach in die richtige Richtung. Größere Schritte (bis zum Achtfachen) senken den Misfit weiter und verbessern Vp oben, verbessern Vs aber nicht. Lesart: Bei Vs liegt das Problem in der Richtung, nicht in der Schrittlänge. L-BFGS war in B3-S2-R1 formal fast immer aktiv, konnte seine eigene Schrittlänge aber nie nutzen. **P-2c auf Stufe 1 (29.11., Kriterien vorab festgelegt, Vergleich gegen B3-S2-R1):** ohne L-BFGS Misfit −84,9 % gegen −82,5 %, Vp-Fehler oben 0,0897 gegen 0,0889 (dieses Kriterium verfehlt); mit L-BFGS Misfit −82,6 % gegen −48,0 %, Vp-Fehler oben 0,0911 gegen 0,1024 (alle drei Kriterien erfüllt). Vs ist in beiden Armen schlechter als in der Kampagne. Der Fall bleibt nicht bestanden. |
| B4 | RTM/LSRTM/RFWI, Marmousi-II, 100 Schüsse (A2-Kampagne), Variante ohne tiefe Frequenzen und mit kurzen Offsets | A2-Daten und Rohbild. **A-1 (1.12., `da81d0b`, lokal auf einem CPU-Kern, 1 h 23 min, Kriterien vorab festgelegt):** Das neue Rohbild ist bitgleich zum A2.5-Rohbild. Erfüllt: langwellige Energie mit Laplace-Filter 0,016 % gegen 11,7 % im Rohbild; Strukturtreffer in allen fünf Tiefenfenstern nicht schlechter als roh, in zwei besser. Verfehlt: Anteil der Zone zwischen Meeresboden und 650 m an der Bildenergie (0,975 gegen 0,9995, verlangt höchstens die Hälfte) und das Verhältnis tief zu flach (2,24-fach statt mindestens 3-fach). Nachgesehen: 81,5 % der Rohbild-Energie liegen in der Empfängerzeile am Meeresboden (kompensiert 43,8 %), bis drei Zeilen darunter fast der ganze Rest; die beiden verfehlten Kriterien messen vor allem diesen Streifen von 20–60 m. In die Migration gingen die vollen, unbearbeiteten Seismogramme (mit Direktwelle, Tauchwellen, Multiplen). Sichtprüfung der Ownerin: Das kompensierte Bild sieht nach einem Reflexionsabbild aus. **A-2 (2.12., `7b7f8df`, GPU, 1 h 18 min, 2,9 GiB Hauptspeicher, 10 CGLS-Schritte, Reflexionsdaten als Differenz zu den Hintergrunddaten, Top-Mute und Empfänger-Taper; vier Kriterien vorab festgelegt, alle erfüllt):** Das quadratische Datenfunktional fällt in jedem Schritt, aber nur auf 82,5 % des Startwerts; das sind etwa 91 % der Restnorm, der Born-Operator erklärt also nur einen kleinen Teil der Reflexionsdaten (im kleinen Fall R-2 fällt das Funktional auf 1,7 %). Anteil der Zone zwischen Meeresboden und 650 m an der Bildenergie 0,085 (Grenze 0,487; A-1: 0,975); RMS tief zu flach 1,055 (verlangt mindestens 0,859); Strukturtreffer in allen fünf Tiefenfenstern nicht schlechter als A-1, im Fenster 2000–2500 m knapp (0,403 gegen 0,395). Sichtprüfung der Ownerin: Das LSRTM-Bild ist ungefiltert deutlich besser als das kompensierte RTM-Bild; mit Laplace-Filter liegt A-1 marginal vorn. Die Ursache des hohen Datenrests (vermutlich Tauch- und Kopfwellen nach der Mute-Grenze) ist nicht nachgewiesen. Der Lauf ist nicht wiederholt, und CPU gegen GPU ist auf B4 nicht verglichen. **B4-W Stufe 3 (10.12., `8408dc2`, GPU auf Rechner 4, LSRTM mit Datenfenster; Kriterien am 8.12. vorab festgelegt, gemessen im Fenster bis 2 km Offset ab 0,3 s nach dem Ersteinsatz an zehn Schüssen): formal nicht bestanden, begrenzter Anspruch.** Arme: A (Offsets bis 2 km, 10 CGLS-Schritte), B (Mute, der mit dem Offset tiefer greift, 10 Schritte), C (der nach vorab festgelegter Regel gewählte Arm A mit 20 Schritten). Der Datenrest im Fenster fällt von 0,994 (Bild vom 2.12.) auf 0,785 (A), 0,906 (B) und 0,710 (C); **verfehlt** ist die Schwelle 0,60. Strukturtreffer bei C in vier von fünf Tiefenfenstern nicht schlechter als am 2.12., im Fenster 2,5–3,0 km um 0,013 unter der Grenze (0,530 gegen 0,5425); **verfehlt.** Erfüllt: Erhaltung im Fenster (1,00) und die Kontrollschüsse, deren Rest ohne Anstieg mitfällt (0,788 bei C) — das Fenster passt also Daten an, die die LSRTM nicht gesehen hat. Sichtprüfung der Ownerin: erfolgt. Der Rest je Schuss reicht bei C von 0,54 am Rand bis 0,82 über dem stark gestörten Mittelteil; das deutet auf das Hintergrundmodell (geplante Stufe 4), ist aber nicht nachgewiesen. C ist nicht ausgereizt (letzter Schritt −0,5 %). RTM-Teilbilder nach vier Offsetklassen ergeben zusammen das RTM-Bild vom 2.12. bis auf 6·10⁻¹⁶; die nahen Offsets (0–2 km) liefern die scharfen Reflektoren, die fernen vor allem langwellige Anteile. Der Bezugswert vom 2.12. ist auf der CPU gerechnet, die Arme auf der GPU (Unterschied etwa 3·10⁻³). 130 Tests einschließlich CUDA liefen auf dem gemergten Stand. **B4-W Stufe 4 (11.12., Programm `8408dc2`, GPU auf Rechner 4, kein Programmcode geändert), formal nicht bestanden, begrenzter Anspruch:** LSRTM wie Arm A (Offsets bis 2 km, 10 Schritte) mit drei weiteren Hintergrundmodellen, jeweils auf 200 m geglättet und mit gleicher Dichte: S = Startmodell der B3-FWI, F = Endmodell der exakten PSV-FWI, L = Endmodell des Legacy-Laufs (nur berichtet); G = geglättetes wahres Modell aus Stufe 3. Fehler der Hintergründe gegen das geglättete wahre Modell (Vp / Vs): G 1,5 / 1,5 %, S 6,4 / 6,4 %, F 5,4 / 6,3 %, L 5,3 / 5,2 %. Vorab festgelegt: (a) F schließt in mindestens 3 von 5 Tiefenfenstern mindestens die halbe Lücke der Strukturtreffer zwischen S und G; (b) F ist in keinem Fenster schlechter als S; (c) der Datenrest von F liegt unter dem von S; (d) Sichtprüfung der Ownerin. Strukturtreffer S / F / L / G je Fenster: 1,0–1,5 km 0,09 / 0,27 / 0,29 / 0,28; 1,5–2,0 km 0,38 / 0,48 / 0,55 / 0,56; 2,0–2,5 km 0,45 / 0,43 / 0,45 / 0,47; 2,5–3,0 km 0,35 / 0,53 / 0,42 / 0,51; 3,0–3,28 km 0,65 / 0,71 / 0,73 / 0,75. (a) **erfüllt** (4 von 5 Fenstern); (b) **verfehlt** (2,0–2,5 km: 0,4325 gegen 0,4450); (c) **verfehlt** (0,874 gegen 0,870); (d) erfüllt. Datenrest in der Maske: G 0,785, L 0,829, S 0,870, F 0,874. **Befunde:** Das FWI-Endmodell rückt die Reflektoren deutlich näher an die richtige Lage, obwohl der globale Modellfehler kaum kleiner ist; im Datenrest zeigt sich das nicht. Das Legacy-Endmodell hat den kleinsten Datenrest der drei und stimmt bis 2,5 km am besten mit dem Bild zu G überein. Über dem gestörten Mittelteil bleibt der Rest bei jedem Hintergrund hoch (Schüsse 60–70 etwa 0,86–0,91, auch bei G); er hängt dort also nicht vor allem am Hintergrund — die Vermutung aus Stufe 3 ist damit nicht bestätigt. Die Übertragung der viskoelastischen B3-Modelle in den elastischen Born-Operator ist hier vertretbar (Q = 10 000), aber kein allgemeiner Nachweis einer viskoelastischen FWI/LSRTM-Kette. **B4-W Stufe 5 (12.12., Programm `8408dc2`, GPU auf Rechner 4, kein Programmcode geändert), formal nicht bestanden, begrenzter Anspruch:** zwei Läufe mit Hintergrund G und dem Fenster aus Arm A: K40 (40 Schritte) und P2 (20 Schritte, `LSRTM_PRECOND = 2`, getrennte Vorkonditionierung für λ und μ); Vergleich ist C (20 Schritte). Vorab festgelegt: (a5) Datenrest in der Maske bei K40 höchstens 0,60; (b5) K40 in keinem Tiefenfenster unter C; (c5) Rest bei P2 um mindestens 0,02 kleiner als bei C; (e5) Sichtprüfung der Ownerin. Datenrest in der Maske C / K40 / P2: 0,710 / 0,665 / 0,688; Kontrollschüsse 0,788 / 0,752 / 0,771; Rest am Rand (Schüsse 10–30) 0,557 / 0,507 / 0,536; über dem gestörten Mittelteil (Schüsse 60–70) 0,817 / 0,788 / 0,800. Strukturtreffer im Fenster 2,5–3,0 km: 0,530 / 0,5425 / 0,550. (a5) **verfehlt** (0,665); (b5) erfüllt, ohne Reserve (das Fenster 2,5–3,0 km trifft die Grenze genau und lag nach 30 Schritten bei 0,5225); (c5) knapp erfüllt (0,021); (e5) erfüllt. **Befunde:** Mehr Schritte lohnen kaum noch — die Schritte 11–20 senken den Rest um 0,075, die Schritte 21–40 zusammen um 0,044. P2 erreicht in 20 Schritten den Misfit, für den die gemeinsame Karte 28 Schritte braucht; gezeigt nur für diesen Hintergrund und dieses Fenster. Der Rest über dem Mittelteil sinkt langsam (0,87 → 0,82 → 0,79) und bleibt der Engpass; seine Ursache ist nicht gemessen. K40 ist nach 10 und nach 20 Schritten bitgleich mit den Läufen A und C. Nicht beansprucht: Konvergenz, die Güte des μ-Bilds und die Wirkung von P2 mit einem FWI-Hintergrund. **B4-W Stufe 6 (12.12., Diagnose, EXPLORATORY, dasselbe Programm, kein Programmcode geändert):** Woher kommt der Rest über dem Mittelteil? Dieselbe LSRTM wie P2 auf zwei künstlichen Datensätzen aus dem wahren Kontrast ohne dessen langwelligen Anteil: X1 mit exakt linearen Born-Daten, X3 mit voller Wellenrechnung. Regel vorab festgelegt: X1 höchstens 0,40 und X3 mindestens 0,65 bedeutet, dass die Nichtlinearität überwiegt. Datenrest nach 20 Schritten über dem Mittelteil / am Rand: X1 0,053 / 0,071; X3 0,786 / 0,593; P2 mit den echten Daten 0,800 / 0,536. Nach der Regel überwiegt die Nichtlinearität; das LSRTM-Verfahren selbst ist nicht der Engpass (lineare Daten erklärt es zu rund 95 %). Vortests: Der Fehler der linearen Näherung beträgt über dem Mittelteil schon bei 3 % des Kontrasts 26 % der Datenenergie, am Rand 2,6 %, und verschwindet für kleine Kontraste wie erwartet; die falsche Dichte macht 7–12 % der Datenenergie aus. **Einschränkung, erst bei der Auswertung gefunden:** X3 enthält auch einen Laufzeitfehler, weil der Kontrast in λ und μ mittelwertfrei ist, nicht in der Langsamkeit. Nichtlinearität und Hintergrund sind deshalb nicht sauber getrennt; wie groß der Laufzeitanteil am Rest ist, ist nicht gemessen. Der Hintergrund G ist im Mittelteil etwas zu schnell (entspricht 37–63 m in 1,5–3 km Tiefe), das P2-Bild liegt dort etwa 60 m zu tief (grobe Werte, Raster 20 m). Gilt für B4 mit Hintergrund G, diesem Fenster und 15-Hz-Tiefpass. Offen: ein Lauf mit den echten Daten und einem laufzeitrichtig geglätteten Hintergrund. **B4-W Stufe 7 (12.12., Diagnose, EXPLORATORY, dasselbe Programm, kein Programmcode geändert):** dieser Lauf, mit den Einstellungen von P2 und einem Hintergrund H, der so glatt ist wie G, aber über die Langsamkeit gemittelt wurde; sein Laufzeitfehler im Mittelteil entspricht höchstens 6 m statt 37–63 m. H nutzt wie G das wahre Modell, es ist also ein Test unter Idealbedingungen. Regel vorab festgelegt: Rest über dem Mittelteil höchstens 0,65 heißt, der Hintergrund trägt wesentlich bei; mindestens 0,75 heißt, er hilft dem Datenrest kaum; zusätzlich muss das Bild dort auf 20 m in der richtigen Tiefe liegen. Rest über dem Mittelteil: 0,752 mit eigenem Bezug und 0,985 mit dem Bezug von P2 (P2: 0,800); am Rand 0,540 und 0,655 (P2: 0,536). Nach der Regel hilft der Hintergrund dem Datenrest kaum; der erste Wert liegt nur 0,002 über der Grenze. Schon vor der LSRTM passen die Daten mit H in der Maske schlechter als mit G (im Mittelteil 32 % mehr Differenzenergie); die Ursache ist nicht untersucht. **Das Bild wird trotzdem deutlich besser:** Der Tiefenfehler im Mittelteil sinkt von 60 m auf 0–20 m, die Strukturtreffer steigen in allen fünf Tiefenfenstern (1,5–2,0 km: 0,593 → 0,725; 2,0–2,5 km: 0,480 → 0,705). Lesart: Der Datenrest ist hier kein gutes Maß für die Güte des Bildes; für das Bild zählt die richtige Laufzeit im Hintergrund. Nicht gezeigt ist, ob sich ein solcher Hintergrund aus Daten gewinnen lässt. Sichtprüfung der Ownerin für Stufe 7: bestanden; für die Bilder aus Stufe 6 gibt es keine eigene Aussage. |
| B5 | Felddaten: ein SH-Profil der Ownerin. Für PSV/RTM bleibt Marmousi-II (B3/B4) der Referenzfall; ein PSV-Felddatensatz ist vorerst nicht vorgesehen (E-4). | Profil von der Ownerin zu benennen |

## 5. Plan

Zeitangaben sind Schätzungen aus dem bisherigen Tempo, keine Zusagen.

### Phase 0 — Konsolidieren (etwa eine Woche)

| Paket | Inhalt |
|---|---|
| K-1 | **Erledigt 21.11.:** PR #111 (CUDA-Link, −0.0-Gradienten), #112 (SH-L-BFGS) und #113 (Ledger) sind gemergt. |
| K-2 | **Nicht gelandet, geparkt:** T1a (privater FD8-Born-Pfad) wurde als PR #115 vorgelegt; die Hosted-CI war rot, der PR ist ohne Merge geschlossen, der Zweig `claude/t1a-fd8-born-private` bleibt erhalten. Die zwei roten Tests (`test_m63c_distributed_objective_directional_fd`, Fall `b2_corner-2-2-3-physical-4-0-0`; `test_psv_viscoelastic_rheology::test_m43_selected_mpi_reproducibility[SV-1-2]`) scheitern beim Auswerten der MPI-Programmausgabe. Ursache offen; ein Zusammenhang mit dem Kandidaten ist weder belegt noch ausgeschlossen. Die Case-3-Qualifikation des eingefrorenen Kandidaten bleibt bestehen. Die Taylor8-Linie ruht (Abschnitt 7). |
| K-3 | **Erledigt 21.11.:** RFWI-C-FD4 mit Statusnotiz geschlossen (Referenz INCOMPLETE, geparkt). Die zwei Quellenbefunde (W², 0/0) sind im Prototyp behoben (RFWI-SANDBOX-01). |
| K-4 | Forschungsprioritäten ins Repo übernehmen (`docs/research_priorities.md`). Das Forschungsjournal bleibt auf Owner-Entscheidung privat. Ledger auf den Stand der gemergten PRs bringen. |
| K-5 | Fertige Performance-Prototypen integrieren: Allokator-Versatz, visko-PSV-Zeilenschleife (beide bytegleich), SH-Checkpoint/Replay. **SH-Checkpoint/Replay integriert 25.11. (PR #124, `b24161a`):** Parameter `SH_EXACT_SEGMENTS` (0 = wie bisher, −1 = automatisch), Ergebnisse bitgleich zum Lauf ohne Checkpointing. Einzelschuss in B2-Größe (1248×592, 40 000 Schritte, L=4): 7,7 GiB statt rechnerisch 332 GiB, Nachrechnen der Segmente 5,6 % der Laufzeit. **Legacy-Wellenfeldablage im exakten visko-PSV-Pfad entfernt, integriert 25.11. (PR #127, `3adf283`):** Die fünf Puffer `forward_prop_*` aus Köhns Verfahren werden dort nicht mehr in voller Größe angelegt; der exakte Pfad hat sie nie gelesen. Ausgaben auf CPU und CUDA bytegleich zum Stand davor, alle anderen Pfade unverändert, kein neuer Parameter. B3-S2-Größe (1000×304, 6000 Schritte): etwa 0,4 GiB statt rund 35 GiB Arbeitsspeicher; die Grenze NX·NY·NT < 2³¹ entfällt für diesen Pfad. Die Speicherausgabe von `mem_fwiPSV` nennt für den exakten Pfad weiter die volle Ablage. |
| K-6 | **Erledigt 21.11.:** lesender Codevergleich PHYSICAL01/Holberg8 gegen den Programmkern. Im Inneren passen beide zusammen (Staggering, Update-Reihenfolge, Holberg8-Koeffizienten, CPML-Rekursion, Checkpoint/Replay, Zielfunktion). Physikalisch verschieden sind Viskoelastizität und Q (nur Programm), der Wasserkontakt mit doppeltem Grenzknoten (nur privat), die Ränder und die CPML-Profilwerte. Der private Pfad ist elastisch in (λ, μ) bei fester Dichte, läuft auf einem Rang mit fester Geometrie und stammt aus `src/PSV/elastic_psv_born.c`. Die A2-Tabelle ist an Holberg8 gebunden. Alles Lesebefund, nichts gebaut oder gerechnet. Folgen: Strang PSV und E-9 bis E-12. |

**Test-Aufräumen (29.11., PR #134, `3fd218b`):** Die lokal fehlschlagenden Tests sind bereinigt, ohne Änderung am Produktionscode der Löser: ein SH-Rundungstest mit begründeter absoluter Toleranz, vier Quantil-Aufrufe ohne das von neueren NumPy-Versionen abgewiesene Argument, und die CUDA-Tests des M9-Fluidpfads, an den veröffentlichten Stand angepasst. Seitdem läuft die volle lokale CI-Auswahl ohne Fehlschlag (zuletzt auf `8c4a956`: 1501 Tests ohne Physik, 1664 Physiktests). Offen: `requirements` verlangt NumPy ab 1.24, die Hosted-CI läuft mit 1.21.5 (Owner-Entscheidung).

### Strang SH — vom Pilot zu Felddaten

| Paket | Fähigkeit im Programm | Nachweis |
|---|---|---|
| S-1 | **Erledigt 21.11.:** L-BFGS und Vs-zuerst-Hierarchie (PR #112) | B1: Pilot r6 besteht erstmals alle Pilotkriterien; L-BFGS erreicht in Iteration 9 das Niveau, für das steilster Abstieg 60 Iterationen brauchte. Restproblem: Dichte-Crosstalk im Arm mit freier Dichte (vorgemerkt für S-4). |
| S-2 | **Integriert 22.11. (PR #120, `b5df20b`), mit begrenztem Anspruch (E-15):** Frequenzstufen (`TIME_FILT`), Zeitfenster um Picks (`TIMEWIN` = 1 mit `TWIN-` und `TWIN+`) und Offset-Mute im exakten Pfad, nach den Festlegungen E-7 und E-14 | Gradient gegen zentrale Differenzen mit aktivem Filter, zweiseitigem Fenster und Maske; bitgleich mit allen Schaltern aus; B1 mehrstufig gegen r6 (r7: Korrektheit belegt, Kriterium zur Q-Rekonstruktion verfehlt, keine Aussage dazu); B2 offen |
| S-3 | **Integriert 24.11. (PR #121, `83a7a32`):** Quellsignalschätzung (`INV_STF`) je Schuss und Stufe im exakten Pfad nach E-17. `INV_STF` = 1: variable Projektion; `INV_STF` = 3: Signal fest je Stufe, optional nur aus nahen Offsets (`OFFSETC_STF`). Der quellunabhängige Misfit gehört zu S-4. | **B1 mit unbekanntem Signal (24.11.), alle vorab festgelegten Kriterien erfüllt:** `INV_STF` = 1 gegen bekannten Ricker bei festem, bekanntem Q: Vs-Modellfehler 0,567 gegen 0,583, Dichtefehler 48,8 gegen 59,7 kg/m³, Kontrollmisfit mit eigener Schätzung 0,087 gegen 0,176 und mit wahrem Signal 0,399 gegen 0,415; Mehraufwand 5 % Laufzeit. Grenzen: Q war fest und bekannt; `INV_STF` = 3 mit `OFFSETC_STF` = 10 m war auf B1 deutlich schlechter (Vs-Fehler 0,614, Kontrollmisfit 2,9-fach, Signalamplitude bis 4,4) und ist für Felddaten nicht qualifiziert; der Anteil der Regularisierung an der Zielfunktion wächst innerhalb einer Stufe mit sinkendem Datenfehler auf 10–29 %. Ein eingefrorener Gradiententest wurde als dokumentierte Testkorrektur auf größere Schrittweiten umgestellt (Rundungsrauschen, mit Gegenprobe). B2 folgt nach K-5. Befund aus r7: Der erste Schritt jeder Stufe gibt jeder aktiven Parameterklasse dieselbe relative Schrittgröße, obwohl die Daten auf Q nur mit 1–4 % der Empfindlichkeit von Vs reagieren; daraus entsteht der größte Teil des Q-Übersprechens. Eine Änderung dieser Skalierung ist Produktionsverhalten und eine Owner-Entscheidung. |
| K-7 | **Integriert 25.11. (PR #126, `389c1d3`):** Einzelschuss in B2-Größe 919 s statt 2197 s je Iteration (Faktor 2,4; Kriterium höchstens 20 min erfüllt), alle 18 Ausgabe-Hashes gleich dem K-5-Stand; ein schrittweiser Bitvergleich gegen den eingefrorenen Rückwärtsschritt ist Teil der Tests. Auftrag: vor S-4 eingeschoben (Owner-Entscheidung vom 25.11.): Rückwärtsschritt des exakten SH-Gradienten beschleunigen, bitgleich ohne Toleranz. Anlass: Eine Iteration kostet etwa 22 Vorwärtsrechnungen, davon etwa 17 im Rückwärtsschritt; algorithmisch nötig wären 2 bis 3. Für ein Feldprofil von 1400×600 Punkten sind das rund 41 min je Schuss und Iteration auf dem Testrechner. | Laufzeitprofil zuerst; Einzelschuss in B2-Größe höchstens 20 min je Iteration (heute 36,4 min); alle Ausgaben bytegleich |
| K-8 | **Integriert 4.12. (PR #144, `d0f4a7f`), mit begrenztem Anspruch (E-27):** Die exakte visko-SH-FWI verteilt die Schüsse auf G ≥ 1 Schussgruppen. Gewählt wird allein über die Prozesszahl, np = G · NPROCX · NPROCY, wie bei Köhns Schussparallelität; keine neuen Records. Jede Gruppe hält das volle Modell und rechnet die Modellraumarbeit selbst; nach jeder Runde werden Zielfunktion, Rohgradienten und Quellenergie in fester Schussreihenfolge addiert. Alle Funktionen des exakten SH-Pfads bleiben mit G > 1 wählbar. Abgewiesen vor der ersten Iteration: mehr Gruppen als Schüsse, G > 1 mit `RUN_MULTIPLE_SHOTS` = 0, zu wenig Knotenspeicher. Vertrag: `docs/sh_k8_shot_parallel_contract.md`. **Gezeigt:** Auf einem Rechenknoten sind alle Ausgaben für jedes G bytegleich zu G = 1 (lokale Tests mit allen Modulen, G = 1 bis 4; vier Mutationsproben erkannt; unabhängiger Review). **Nicht beansprucht:** eine Beschleunigung — das Leiterkriterium dazu ist verfehlt (Zahlen bei B2). Grenzen: Die Gleichheit der Gruppen ist auf mehreren Knoten nicht gezeigt, und keine Laufzeitprüfung bemerkt eine Abweichung (ein Wächter ist ein Folgepaket vor dem ersten Mehrknotenbetrieb); die alten SH-Pfade laufen mit G > 1 redundant und bleiben nicht unterstützt; mit Vorkonditionierer und mehreren Schüssen ist G = 1 nicht mehr bytegleich zum Stand davor, weil die Quellenergie jetzt je Schuss gebildet und in Schussreihenfolge addiert wird (Modelle nach vier Iterationen höchstens 2,5 · 10⁻⁶ relativ; gemessen, keine Toleranz); die Lauftests laufen nur lokal, in der Hosted-CI läuft der Vertragstest. | B2 mit 12 Schüssen, eine gegen drei Gruppen: Gleichheit erfüllt, Beschleunigung verfehlt (Zahlen bei B2) |
| S-M | **Integriert 27.11. (PR #130, `795ab6d`):** Update-Maske (0/1 aus Datei; `SWS_TAPER_FILE`, `TFILE`) und Quell-Taper (`SWS_TAPER_GRAD_SOURCES`, `SRTSHAPE` = 3 für sin², `SRTRADIUS`, `FILTSIZE`; Minimum über die Schüsse) im exakten SH-Pfad. Die Maske hält Bereiche wie die Deckschicht über Iterationen, Stufen und Neustart bitgleich fest und ändert die Zielfunktion nicht; der Taper wirkt nur auf Suchrichtung und Startmetrik, roher Gradient und L-BFGS-Paare bleiben unberührt. Mit allen Schaltern aus bitgleich zum Stand davor. Vertrag: `docs/sh_mask_01_contract.md`. Grenzen: Die 55 Tests auf Programmebene laufen nur lokal, in der Hosted-CI laufen 81 Tests der drei Maskenfunktionen; der rohe Gradient ist schon ohne Maske über MPI-Aufteilungen nur bis etwa 1e-7 gleich; eine harte Maske auf einer Deckschicht mit unsicherer Geschwindigkeit kann Datenfehler in den Untergrund zwingen (bei Felddaten die Deckschicht zuerst bestimmen). Die Rangfolge zweier Fehlercodes der Maskendatei ist im Vertrag nachgetragen (PR #134). | B2-Vorablauf mit Maske, ohne und mit Taper: alle vorab festgelegten Kriterien erfüllt (Zahlen bei B2); davor der Nachweisbarkeitstest |
| S-T | **Integriert 2.12. (PR #139, `fd55aa3`), mit begrenztem Anspruch:** In der exakten visko-SH-FWI drei einzeln und kombiniert wählbare Schalter für Modelle mit Topographie und langer Empfängerauslage (Records 138–145, Standard aus): der Empfängerterm des Beleuchtungs-Vorkonditionierers als Summe über die tatsächlichen Empfängerpositionen statt der Linienformel ab der Modelloberkante (`OPT_PRECOND_REC_TERM`); ein sin²-Empfänger-Taper der Suchrichtung, nur dämpfend, mit Untergrenze (`SWS_TAPER_GRAD_RECEIVERS`, `RECTAPER_RADIUS`, `RECTAPER_FLOOR`); ein Tiefen-Taper der Suchrichtung ab der ersten freien Maskenzelle je Spalte, optional mit Tiefenverstärkung und Clip (`SWS_TAPER_GRAD_TOPO`, `TOPOTAPER_LENGTH`, `TOPOTAPER_EXP`, `TOPOTAPER_CLIP`). Gesamt-Taper ist das Minimum aus Quell-, Empfänger- und Tiefen-Taper. Kein lateraler Taper (E-20). Roher Gradient, Zielfunktion, Liniensuche und L-BFGS-Paare unverändert; mit allen Schaltern aus bitgleich zum Stand davor. Vertrag: `docs/sh_precond_topo_01_contract.md`. **Gezeigt:** Zwei unabhängige Reviewer haben alle drei Größen aus der Definition nachgerechnet (bitgleich); Empfänger- und Tiefen-Taper beseitigen jeweils den Empfänger-Kamm, ohne die Datenanpassung zu verschlechtern. **Nicht beansprucht:** eine Aussage über die breite Modelländerung am quellfernen Ende; zwei der vier Leiterkriterien sind in allen Armen verfehlt (Zahlen und Einordnung bei B2). Grenzen: Die Tiefenverstärkung hat keine obere Grenze (ein Überlauf bricht den Lauf nach dem ersten Gradienten ab, ohne ein Modell zu schreiben); mit Tiefenverstärkung kann der Gesamt-Taper über 1 liegen; die Taper-Datei des exakten SH-Pfads nimmt weiter nur 0 und 1 an; der exakte PSV-Pfad weist die Records ab. | B2 als Lauf V2 gegen V1: kein Arm bestanden (Zahlen bei B2) |
| S-4 | **Integriert 6.12. (PR #149, `6706254`):** Normierte Kreuzkorrelation als wählbare Zielfunktion der exakten visko-SH-FWI (`LNORM` = 5). Je Spur J = −(a·b) / (√(a·a + ε²) ‖b‖) mit synthetischer Spur a und beobachteter Spur b; ε = `NKK_FLOOR` mal mittlere Norm der beobachteten Spuren je Schuss (Record 177, Standard 10⁻³). Der Boden ε hält die Zielfunktion für Spuren ohne Signal endlich und glatt; eine Spur mit 1 % der mittleren Norm zählt noch zu 99,5 %, eine mit 0,1 % zu 71 %. Record 176 `NKK_SCOPE` wählt, ob je Spur oder je Schuss normiert wird. Der Gradient bleibt exakt; mit `LNORM` = 2 ist das Programm bitgleich zum Stand davor. Records 178–180 bleiben für Folgepakete reserviert. Vertrag: `docs/sh_s4_robust_misfits.md`. **Gezeigt:** Gradient gegen zentrale Differenzen, Bitvergleich mit dem Stand davor, unabhängiger Review. **Nicht gezeigt:** Nutzen bei Felddaten, Robustheit gegen Zyklussprünge, der Bereich „je Schuss“ im Leiterfall, `INV_STF` = 1 zusammen mit `LNORM` = 5. **Offen:** Spurnormierung der Einhüllenden (Envelope) und AGC als Folgepakete. | **B1 (5.12.), alle vier vorab festgelegten Kriterien erfüllt.** Vier Arme: L2 und NKK, je mit sauberen Daten und mit Daten, deren Spuren je Empfänger mit einem festen Faktor zwischen 1,0 und 4,0 skaliert sind. Vs-Modellfehler relativ zum Start: mit gestörten Daten 0,590 (NKK) gegen 0,763 (L2); mit sauberen Daten 0,591 (NKK) gegen 0,583 (L2). Fehler in der Lockerungszone mit gestörten Daten 0,264 (NKK) gegen 0,361 (L2). Die NKK ist damit unempfindlich gegen falsche Spuramplituden und kostet auf sauberen Daten nichts Nennenswertes. Ein Lauf je Arm, synthetische Daten, Q fest. B2 und B5 stehen aus. |
| SH-CUDA-01 | **Integriert 11.12. (PR #161, `9459fe4`):** Die exakte visko-SH-FWI rechnet je Schuss Vorwärtslauf, Rückwärtslauf und Materialgradienten auf einer CUDA-Grafikkarte, ebenso die viskoelastische SH-Vorwärtsrechnung (`MODE` 0). Gewählt wird mit der Umgebungsvariable `DENISE_SH_BACKEND=cuda` im Programm `denise_cuda`; kein neuer Record. Vorwärts in einfacher Genauigkeit, rückwärts in der doppelt genauen Zellarithmetik des K-7-Schritts, in der Rechenreihenfolge der CPU und ohne zusammengezogene Multiplikation-Addition. Die Vorwärtsgeschichte bleibt auf der Karte: volle Ablage oder Checkpoints in einer oder zwei Ebenen, vor der ersten Iteration nach dem freien Kartenspeicher gewählt. Der CPU-Weg ist unverändert. Vertrag: `docs/sh_cuda_01_contract.md`. **Gezeigt:** GPU gegen CPU mit einem Prozess: Seismogramme bitgleich, Gradienten innerhalb der eingefrorenen Grenzen (FD4 mit freier Oberfläche, FD8 mit CPML); alle Speicherpläne untereinander bytegleich; ohne GPU bitgleich zum Stand davor; Gradient gegen zentrale Differenzen in 7 von 7 Fällen bis 3,3·10⁻⁴; zwei unabhängige Durchsichten (bestanden mit Hinweisen). **Grenzen:** eine Karte und ein MPI-Prozess, zwei Prozesse werden abgewiesen; kein eigener Punktprodukttest auf der GPU — die Konsistenz von Vorwärts- und Rückwärtslauf ist mittelbar belegt, über die Bitgleichheit mit dem CPU-Paar und dessen Tests (Owner-Entscheidung); in der Hosted-CI laufen nur die drei Tests ohne GPU, die vier GPU-Tests nur lokal. | B2 in der Größe von V3 (16 Schüsse, 20 Hz): 63,2 s gegen 987,6 s je Schuss und Iteration (15,6-fach), Misfitverlauf über 8 Iterationen auf 7 Stellen gleich, Modell höchstens 4,3·10⁻⁴ m/s verschieden, höchstens 7,9 GiB Kartenspeicher. Danach 16 Iterationen V3D in 4,2 h und V4 (Zahlen bei B2) |
| FWI-OBJECTIVE-ONLY-01 | **Integriert 12.12. (PR #167, `a32913c`):** Mit `ITERMAX` = 0 rechnet die exakte visko-SH-FWI die Zielfunktion des eingelesenen Modells aus und endet: kein Gradient, keine Liniensuche, keine Modelländerung. Jede Stufe der Workflow-Datei wird am selben Modell ausgewertet, zum Beispiel 20 Hz und 30 Hz in einem Lauf, mit Filter, Zeitfenster, Offset-Mute, Quellsignalschätzung und Zielfunktion der FWI. Ausgabe `<MISFIT_LOG_FILE>.objective` mit einer Zeile je Schuss und der Summe je Stufe, 17 Stellen. Kein neuer Eingabesatz; läuft auf der CPU mit einem oder mehreren Prozessen und Schussgruppen und auf einer CUDA-Grafikkarte in den Grenzen von SH-CUDA-01. Zweck: Kontrollschüsse und gespeicherte Modelle bewerten; bisher brauchte das einen FWI-Lauf mit einer Iteration, und bei einer gescheiterten Liniensuche ging der Wert verloren. `ITERMAX` ≥ 1 ist unverändert; ein Tippfehler `ITERMAX` = 0 wertet aus, statt zu invertieren, die Logzeile nennt den Modus. Vertrag: `docs/sh_objective_only_01_contract.md`. | Summe und Schusswerte bitgleich zur ersten Zielfunktion der FWI (L2, Kreuzkorrelation, Filter, Fenster und Mute, `INV_STF` 1 und 3, FD8 mit freier Oberfläche); Grenze: Schusswerte mit `INV_STF` 1 oder 3 und `LNORM` 2 sind nur über die Summe geprüft. Decks mit `ITERMAX` ≥ 1: 3 × 82 Dateien bytegleich zum Ausgangsstand. CUDA gegen CPU innerhalb 10⁻³ wie bei SH-CUDA-01. Kein Operator geändert, deshalb entfallen Skalarprodukt- und Gradiententest. Eine unabhängige Durchsicht mit Nachprüfung. **B2 (12.12., GPU auf Rechner 4, 18 Läufe in 211 s, Kriterien vorab festgelegt):** 22 von 22 früheren Kontrollwerten getroffen, größte Abweichung 3,4·10⁻⁷ (Grenze 10⁻⁴; die alten Werte sind nur auf 7 Stellen gespeichert); alle fehlenden 30-Hz-Werte liegen vor, auch die zwei, die bei V4 mit der Liniensuche verloren gingen. Ein Lauf liefert beide Frequenzen in 11,7 s statt 68 bis 88 s je Frequenz. Summe der drei Kontrollschüsse bei 30 Hz: Start 66,45; V3D 0,848; V4 0,774; V5 0,905. V4 senkt sie gegenüber V3D also um 8,7 %, bei 20 Hz liegt V4 um 4,2 % höher; am Modell hatte V4 keinen Gewinn gebracht. V5 (29 Schüsse) liegt bei 20 Hz gleichauf mit V3D (+0,1 %) und bei 30 Hz um 6,8 % höher. Grenzen: drei Kontrollschüsse, ein synthetischer Fall, Datenmisfit und kein Modellfehler. |
| S-5 | Erste Felddaten-SH-FWI | B5 |

### Strang PSV — exakte visko-FWI als Köhn-Workflow

| Paket | Fähigkeit im Programm | Nachweis |
|---|---|---|
| P-1 | **Integriert 25.11. (PR #123, `b687c91`), mit begrenztem Anspruch:** Mehrschuss und Frequenzstufen im exakten visko-PSV-Pfad für FD4, L=1 und ungewichtete Geschwindigkeitsresiduen, CPU-MPI und CUDA. **B3-S-Kriterium K4 nicht erfüllt** (Vs-Modellfehler im oberen Band −0,18 % statt mindestens −2 %); keine Aussage zur Modellrekonstruktion. Im neuen Umfang abgewiesen: freie Oberfläche, FD8, Zeitfenster, Spurnormierung, integrierte Residuen; die Gradientenabbildung ist für Vs = 0 nicht definiert. Verlauf, Stand 21.11.: Kandidat lokal; Mehrschuss-Gradient gleich Summe der Einzelschüsse, Gradient gegen zentrale Differenzen für alle fünf Klassen, vier MPI-Aufteilungen bytegleich, zwei Stufen mit akzeptierten Schritten. CPU und GPU sind bytegleich, wenn CUDA ohne FMA-Kontraktion baut (E-13); der Laufzeitverlust beträgt 4,3 %, der Build ohne FMA ist damit Standard. Stand 22.11.: letztes Sample nach E-14 umgesetzt (im PSV-Testfall 10,6 % der Zielfunktion). Stand 23.11.: Forward-Vergleich nach E-16 erfüllt, B3-S-Lauf ohne nennenswerte Modellverbesserung (siehe B3-S): 97 % der Vs-Änderung liegen an der Empfängerzeile, weil die Schrittlänge sich nach dem größten Gradientenwert richtet und der exakte Pfad weder Quell-Taper noch Vorkonditionierung zulässt (P-2). Der unabhängige Diff-Review vom 23.11. lautete FAIL (unter anderem zugelassene Fenster- und Integrationsschalter ohne passende Adjoint-Quelle); nach den Korrekturen bestanden die Delta-Reviews. Veröffentlicht als ein Commit, weil die lokale Entwicklungshistorie nicht übertragen werden sollte. | B3-S mit Q-Hintergrund; gegen Köhn ein Forward-Vergleich bei gleicher Dämpfung (E-16) |
| P-2 | **P-2c integriert 30.11. (PR #135, `8c4a956`), mit begrenztem Anspruch (E-19):** Im exakten visko-PSV-Pfad, nur zusammen mit `OPT_BOUNDS` = 1, sind wählbar: ein adaptiver Startschritt der Liniensuche (`OPT_ALPHA_ADAPT`, `OPT_ALPHA_ADAPT_FACTOR`, mit der Bedeutung des SH-Pfads: Beginn bei min(`EPS_SCALE`, Faktor × zuletzt angenommene Schrittweite), jede Stufe beginnt wieder bei `EPS_SCALE`) und mit dem neuen Record `OPT_LS_FAIL_NEXT_STAGE` (Standard 0) der Wechsel in die nächste Stufe nach einer gescheiterten Liniensuche; der Lauf endet dann trotzdem mit einem Fehlercode. Ist einer der Schalter an, benennt das Programm jedes Stufenende (`MAX_ITERATIONS`, `STATIONARY`, `LINESEARCH_FAILED` mit Unterfall, `NUMERICAL_ERROR`). Vorwärtsoperator, Adjoint, Gradient, Zielfunktion, Armijo-Bedingung, Projektion und L-BFGS sind unverändert; mit beiden Schaltern aus bitgleich zum Stand davor (vier Decks und ein Abbruchfall, CPU und CUDA). Vertrag: `docs/psv_p2c.md`. **Nicht beansprucht:** dass die Regel die Liniensuche robuster macht (der Kontrollfall PSV-VS-RES-01 mit der neuen Regel brach in Stufe 2, Iteration 24 mit `LINESEARCH_FAILED` ab — Kriterium verfehlt), dass sie Vp oder Vs auf B3-S2 verbessert (Zahlen bei B3-S2), oder größere Schritte: Die Regel probiert eine Teilfolge der bisherigen Halbierungsfolge; größere Schritte gibt es nur über ein höheres `EPS_SCALE`. Grenzen: Liefern alle Probeläufe eine nicht endliche Zielfunktion, heißt das Stufenende `LINESEARCH_FAILED`, nicht `NUMERICAL_ERROR` (Entscheidung der Ownerin: bleibt als Grenze); eine Folgestufe, die nach einem Stufenwechsel regulär zu Ende läuft, ist nicht gezeigt; die Vergleiche gegen Binärdateien des Vorstands und die CPU/CUDA-Vergleiche laufen nur lokal. Die exakte SH-FWI weist `OPT_LS_FAIL_NEXT_STAGE` ≠ 0 ab. **P-2b integriert 29.11. (PR #132, `1fa4159`), mit begrenztem Anspruch (E-18):** Im exakten visko-PSV-Pfad (FD4, L=1, CPU und CUDA) sind wählbar: Quell-Taper je Schuss für die Suchrichtung (`SWS_TAPER_CIRCULAR_PER_SHOT`, `SRTSHAPE` = 3, `SRTRADIUS`, `FILTSIZE`), Beleuchtungs-Vorkonditionierer (`OPT_PRECOND` = 2), L-BFGS (`OPT_LBFGS`), Skalierung je Klasse oder gemeinsam für Vp und Vs relativ zum Modell am Stufenbeginn (`OPT_STEP_SCALING` = 2 oder 3) und, mit dem neuen Record `OPT_BOUNDS` (Standard 0), eine projizierte Liniensuche: Probeschritte werden auf die Modellgrenzen geklemmt statt verworfen, mit Armijo-Bedingung am ausgeführten Schritt und L-BFGS mit aktiven Grenzen. Dazu eine Prüfung jedes Probeschritts und des Startmodells auf vp > 0, vs > 0 und vp/vs > 2/√3 (positiver Kompressionsmodul). Vorwärtsoperator, Adjoint, roher Gradient und Zielfunktion sind unverändert; mit allen Schaltern aus sind die Ausgaben bitgleich zum Stand davor. Verträge: `docs/psv_p2_search_direction.md`, `docs/psv_p2b.md`. **Stand der drei Ansprüche:** A (Optimierer) — Tests, Reviews und vollständige Läufe erfüllt, aber das Kriterium zum Kontrollmisfit ist in der 5-Hz-Stufe verfehlt, A damit nicht vollständig erfüllt. B (Vs-Rekonstruktion im Kontrollfall PSV-VS-RES-01) — der erste Lauf mit `STEPMAX` = 6 ist verfehlt (Abbruch an der Armijo-Bedingung); mit `STEPMAX` = 12 sind alle drei Kriterien erfüllt, belegt durch einen Blindlauf mit umgekehrtem Vorzeichen der Anomalie. C (Güte auf B3-S2-R1) — **verfehlt**, kein Güte-Anspruch; L-BFGS zeigte dort keinen Vorteil gegenüber der Variante ohne (Zahlen bei B3-S2). **Verhaltensänderung für vorhandene Eingabedateien:** Der exakte PSV-Pfad weist Einstellungen ab, die er bisher still ignorierte (alte Gradienten-Taper `SWS_TAPER_GRAD_*` und `SWS_TAPER_FILE` ≠ 0, `OPT_WEIGHT_*` ≠ 1, `OPT_ALPHA_ADAPT` ≠ 0, Werte außerhalb der zulässigen Bereiche, `OPT_PRECOND`, `OPT_LBFGS` oder `OPT_DIAG_OUT` ohne `OPT_STEP_SCALING` 2 oder 3). Die Vorlage `par/DENISE_marm_OBC.inp` der Python-Schnittstelle setzt `SWS_TAPER_GRAD_HOR` = 1 und muss für den exakten Pfad angepasst werden. Der alte Taper je Schuss weist in allen alten Pfaden `SRTSHAPE` außer 1 und 2 ab; die exakte SH-FWI weist `OPT_BOUNDS` ab. **Grenzen:** Modelle mit Vs = 0 (Wasser) sind mit `OPT_BOUNDS` = 1 nicht invertierbar; untere Schranken 0 ändert das Programm nicht; die Liniensuche beginnt jede Iteration bei `EPS_SCALE` und halbiert höchstens `STEPMAX`-mal; L-BFGS ist zwischen MPI-Aufteilungen und CPU/CUDA nur bis 1e-6 des Feldmaximums zugesichert. In der Hosted-CI werden die Gleichheitstests gegen Vergleichs-Binärdateien und die CPU/CUDA-Gleichheitstests übersprungen; sie sind lokal und im unabhängigen Review belegt. Ein eigener Punktprodukttest am Programm fehlt für den nichtlinearen visko-PSV-Pfad (die Transponierten-Identitäten sind an einer unabhängigen Referenz geprüft, der Gradient am Programm gegen zentrale Differenzen). **Folgepunkte, noch nicht beauftragt** (Schrittweite aus der vorigen Iteration und geordnetes Stufenende sind mit P-2c erledigt)**:** ein Zwischenfall B3-S2-NEAR mit näherem Vs-Start (siebtes Audit); klären, warum Vs auf B3-S2 nicht vorankommt (Startmodell, tiefere Frequenzen, Datenauswahl, freie Oberfläche in P-3); Punktprodukttest am Programm; Vorlage der Python-Schnittstelle; Behandlung von Vs = 0 vor dem Wasserkontakt (P-5). Frühere Einträge: **Kandidat geparkt, Nachfolger P-2b beauftragt (26.11.):** Die Diagnose-Sandbox (EXPLORATORY) ergab: Der Abbruch entsteht, weil die Schrittregel einen Probeschritt verwirft, sobald eine einzige Zelle eine Modellgrenze verletzt; die Skalierung je Klasse gibt Vs zu viel Schritt (im Kontrollfall so viel wie Vp); eine gemeinsame Normierung in relativen Variablen halbiert das Übersprechen und verbessert Vp, verhindert den Abbruch aber nicht. Die Vs-Richtung bleibt schwach und in der Tiefe negativ, auch bei konsistenter Dichte und auch wenn nur Vs falsch ist — das deutet auf Startmodell, Nichtlinearität und Akquisition, nicht auf Übersprechen oder Dichte. **P-2b:** Taper und Vorkonditionierer wie im Kandidaten, gemeinsame Normierung, Projektion auf die Modellgrenzen mit Armijo-Bedingung am ausgeführten Schritt, L-BFGS mit aktiven Grenzen und Paaren aus dem rohen Gradienten. Schnittstelle über Köhns Parameter (schussweiser Taper), neu nur `OPT_STEP_SCALING` = 3 und `OPT_BOUNDS`. Drei vorab getrennte Ansprüche: A Optimierer funktioniert, B Vs-Rekonstruktion in einem kleinen Kontrollfall, C B3-S2 mit den unveränderten Kriterien; Integration mit begrenztem Anspruch ist möglich, wenn A und B erfüllt sind, nur durch Owner-Entscheidung. „Vp zuerst" und Empfänger-Taper sind nicht Teil des Pakets. Stand 27.11.: Umsetzung als lokaler Kandidat fertig (gemeinsame Normierung, projizierte Liniensuche, aktive Grenzen, Diagnoseausgabe); der unabhängige Review steht aus, Läufe zu den Ansprüchen A bis C sind noch nicht gerechnet. Frühere Einträge: **Angehalten, nicht integriert (Stand 25.11.):** Kandidat lokal (Quell-Taper, Beleuchtungs-Vorkonditionierer, Skalierung je Klasse, L-BFGS für Vp und Vs; Diff- und Delta-Reviews bestanden). **B3-S2 nicht bestanden:** Alle fünf Arme brachen in Stufe 1 ab (Iteration 8 bis 17), weil Zellen die untere Vs-Schranke erreichten und die unveränderte Schrittregel solche Probeschritte verwirft. Lesende Diagnose: Die Modelländerung zeigt für Vp brauchbar zur Wahrheit (Kosinus 0,47–0,62), für Vs kaum (0,13–0,18). Das Ergebnis bleibt nach E-15 „nicht bestanden". Fünftes externes Audit: anhalten, erst Diagnose. Seit 25.11. Diagnose-Sandbox (EXPLORATORY, bis 02.12.): Stufe 1 — der rohe Vs-Gradient ist an Quelle und Randschicht lokal richtig (gegen zentrale Differenzen höchstens 0,009 %, unabhängig nachgerechnet); offen sind die Vs-Empfindlichkeit der Daten und der Einfluss der getrennten Skalierung je Klasse. Über Grenzbehandlung, Skalierung und einen neuen Durchgang entscheidet die Ownerin nach der Sandbox. Auftrag: Wirksame Suchrichtung im exakten Pfad, als ein Paket in drei Schritten mit kontrolliertem Vergleich: Quell-Taper als Suchrichtungsoperator (Empfänger-Taper nur nach eigener Vergleichsmessung), Beleuchtungs-Vorkonditionierer, L-BFGS mit Klassenskalierung (Bausteine aus dem SH-Strang wiederverwenden). Der rohe exakte Gradient bleibt separat erhalten. | Zwei Fälle mit getrennten Rollen: das bisherige B3-S als Diagnosefall mit seinem verfehlten K4, und eine Fassung mit unabhängigem Vs aus dem ursprünglichen elastischen Marmousi2 mit neu und vorab festgelegten Kriterien. Dessen langsame Scherwellen-Zonen (Vs bis 286 m/s) sind bei 20 m Gitterabstand nicht auflösbar; Raster, untere Vs-Schranke und Startmodell legt die Ownerin vor dem ersten Lauf fest. |
| P-3 | **Freie Oberfläche integriert 2.12. (PR #140, `c1d8233`):** Die exakte visko-PSV-FWI (FD4, L=1, CPU seriell und MPI, CUDA) rechnet mit ebener freier Oberfläche bei bekanntem Quellsignal. Randbehandlung: die Oberfläche des M9-Born-Operators, ergänzt um die Dämpfung — die vertikale Dehnung an der Oberfläche wird je Zeitschritt so gelöst, dass die Normalspannung einschließlich der Speichervariablen exakt null ist; die Speichervariablen laufen weiter; kein neuer gespeicherter Zustand. Rückwärtsrechnung mit der exakten Transponierten; die obere Randschicht ist mit Oberfläche aus; die Aktualisierungsmaske lässt die obersten Zeilen frei. Neuer Record 170 `FREE_SURF_EXACT` (Standard 0) wählt die Oberfläche der reinen Vorwärtsrechnung: 0 = Köhns Routine wie bisher, 1 = die neue Oberfläche; die Inversion nimmt immer die neue; eine Protokollzeile nennt, welche gerechnet wird (E-23). Warnung unter 15 Gitterpunkten pro Rayleigh-Wellenlänge bei der höchsten genutzten Frequenz. Vertrag: `docs/psv_p3_free_surface.md`. **Nachweise:** unabhängige FP64-Referenz, vor der Umsetzung eingefroren und vom Reviewer gegen ein getrennt hergeleitetes Kleinstmodell bestätigt; Punktprodukttest am Programm 4e-8; Gradient gegen zentrale Differenzen für alle fünf Klassen an der Oberfläche höchstens 0,25 %; Grenzfall ohne Dämpfung gegen den M9-Vorwärtsoperator 4,4e-7; CPU und CUDA bytegleich; Rayleigh-Referenzfall im Halbraum (Phasengeschwindigkeit auf 0,14 %, H/V −0,35 %, räumliches Q −3,6 bis −5,2 %; Toleranzen 0,3 %, 1,5 %, 10 %); ohne Oberfläche bitgleich zum Stand davor, der alte Pfad unverändert. **Leiterfall PSV-FS-LAND-01** (kleines Landmodell, nahes Startmodell, richtiges Q, Daten aus demselben Operator, zwei Stufen 5 und 8 Hz): Lauf 1 **verfehlt** (Vs oben kam nicht voran — die Aktualisierungsmaske sperrte die obersten Zeilen noch als Randschicht; behoben); Lauf 2 und 3 auf der GPU **abgebrochen** (nicht bewertbar); Lauf 4 auf der CPU **erfüllt** alle vier Kriterien (Misfit −98,5 % und −56,6 % je Stufe, Vs-Fehler in den oberen 50 m −52,6 %, darunter keine Verschlechterung). Gezeigt sind Randphysik und Funktion, nicht der Nutzen für die Land-FWI im Allgemeinen. **Grenzen:** Zwei Oberflächen im Programm — der alte Pfad und die reine Vorwärtsrechnung mit Record 170 = 0 nutzen weiter Köhns Routine; deren viskoelastische Fassung normiert die Moduln mit der Quellfrequenz statt mit der Relaxationsfrequenz und konvergiert bei verschiedenen Frequenzen nicht gegen die richtige Lösung (etwa −0,16 % in der Rayleigh-Geschwindigkeit bei Q = 20, vom Audit am Quellcode bestätigt); nicht geändert, kein Vergleich mit Köhn als Nachweis (E-22). Synthetische Daten für eine Inversion mit freier Oberfläche sind mit Record 170 = 1 zu erzeugen. CUDA unter WSL: zwei nicht erklärte Abbrüche in den Leiterläufen; eine Speicherprüfung desselben Laufs auf nativem Linux fand 0 Fehler, wenn der Lauf durchläuft, ist er bytegleich zur CPU. Weiter abgewiesen: Topographie, Quelle in der obersten Zeile, Vs = 0 in der Oberflächenzeile, FD8. **Noch offen:** Quellsignalschätzung im exakten PSV-Pfad (zweiter Schritt von P-3) und die Datenauswahl (Paket P-3b). | Rayleigh-Referenzfall erfüllt; PSV-FS-LAND-01 mit dem vierten Lauf erfüllt; B3 mit freier Oberfläche später |
| P-3b | **Integriert 4.12. (PR #143, `fab9fa6`), mit begrenztem Anspruch (E-26):** Datenauswahl in der exakten visko-PSV-FWI (FD4, L=1, CPU seriell und MPI, CUDA), wählbar je Frequenzstufe: Zeitfenster um Picks (`TIMEWIN` = 1 mit `TWIN-`, `TWIN+`, `GAMMA`; ein Pick je Empfänger für beide Komponenten), Offset-Sperre (`OFFSET_MUTE`, `OFFSETC`), Spursperre aus Datei (`TRKILL`) und zwei feste Amplitudengewichte (Records 171–174, Standard aus: `DATA_WEIGHT` = 1 Spurnorm über beide Komponenten mit Boden `DATA_WEIGHT_EPS`, = 2 Potenz des Offsets mit `DATA_WEIGHT_POWER` und `DATA_WEIGHT_REF`). Die Gewichte werden je Stufe einmal aus den beobachteten Daten gebildet. Zielfunktion ½ Σ (W (s − B d))², adjungierte Quelle W² r; der Gradient bleibt exakt. Mit allen Schaltern aus bitgleich zum Stand davor. Vertrag: `docs/psv_p3b_data_selection.md`. **Gezeigt:** Zielfunktion gegen eine unabhängige Rechnung (relativ 2 · 10⁻⁶), Gradient gegen zentrale Differenzen je Operator und in Kombination (höchstens 0,47 %, Toleranz 2 %), eine gegen vier Prozesse bytegleich, CPU gegen CUDA mit bytegleichen Rohgradienten. **Nicht beansprucht:** ein Nutzen der Auswahl für das rekonstruierte Modell. **Leiterfall PSV-FS-LAND-02** (Landmodell mit anspruchsvollerem Start, Kriterien vorab festgelegt): Funktion erfüllt (alle Läufe ohne Abbruch). **Verfehlt:** Der Vs-Fehler in 0–50 m sinkt mit Auswahl nur um 5,5 % (22,37 % → 21,13 %) statt um mindestens 20 %; ohne Auswahl ist das Ergebnis besser (20,42 %) statt um mindestens 10 % schlechter; in der Tiefe steigt der Fehler um 2,6 % (Vs) und 2,0 % (Vp) bei einer Grenze von 2 %. Grenzen: Die Records 171–174 werden nach Position gelesen (der Name wird nicht geprüft, ein Zahlenpräfix genügt); nach Record 170 wird eine eingerückte Zeile mit einem Namen aus nur einem Zeichen mit Meldung abgewiesen (dokumentierte Grenze, der unabhängige Prüfer wertete sie als Fehler); `TIMEWIN` 2–5 werden abgewiesen; Fenster auf Oberflächenwellen innerhalb eines Laufs laufen als Kette von Läufen; G1 bei verrauschten Daten ist nicht geprüft. AGC-Zielfunktion und modellabhängige Spurnormierung sind spätere Pakete. | LAND-02: Funktion erfüllt, die drei Kriterien zur Rekonstruktionsgüte verfehlt. Vom neunten Audit empfohlen und noch nicht beauftragt: ein einfacherer Fall zwischen LAND-01 und LAND-02 mit getrennten Armen je Auswahlart |
| P-3c | **Integriert 6.12. (PR #151, `7256809`):** Quellsignalschätzung je Schuss in der exakten visko-PSV-FWI. `INV_STF` = 1: variable Projektion, das Signal wird bei jeder Auswertung der Zielfunktion neu geschätzt; `INV_STF` = 3: Signal je Stufe fest, optional nur aus nahen Offsets (`OFFSETC_STF`). Ein Signal je Schuss für vx und vy gemeinsam, mit den Gewichten der P-3b-Datenauswahl; der Schätzer des SH-Pfads (S-3) wird unverändert benutzt. Quelltypen 1–4 auf der CPU (seriell und MPI), Typ 1 auf CUDA. Keine neuen Records. Die Dämpfung der Schätzung (`EPS_STF` mal mittlerer Eigenwert) wird je Schuss und Stufe eingefroren; damit bleibt der Gradient exakt. Bei der Explosionsquelle ist das erste Sample des Signals 0, weil die Quelle die zentrierte Zeitableitung einspeist. Mit `INV_STF` = 0 bitgleich zum Stand davor. Vertrag: `docs/psv_p3c_stf.md`. **Gezeigt:** Gradient gegen zentrale Differenzen, Rückgewinnung des Signals, 1×1 gegen 2×2 Prozesse bytegleich, CPU gegen CUDA bytegleich, unabhängiger Review. **Bekannte Grenze:** Ungefilterte Explosionsstufen brauchen `EPS_STF` = 10⁻⁵ statt 10⁻³ (Eigenschaft der Dämpfung; das Programm warnt). **Nicht gezeigt:** `INV_STF` = 3 auf Landdaten, Daten mit Rauschen, Schätzung mit mehreren Schussgruppen, Quelltypen 2–4 auf CUDA. | **PSV-FS-LAND-01-STF (6.12.), alle vier vorab festgelegten Kriterien erfüllt.** Drei Arme zu je 2 Stufen × 10 Iterationen: bekanntes Signal, falsches festes Signal, Schätzung mit `INV_STF` = 1. Vs-Fehler oben: 0,0143 mit Schätzung gegen 0,0163 mit bekanntem Signal (Start 0,0346, Grenze 0,0209); mit falschem festem Signal 0,0613, schlechter als der Start. Geschätztes Signal: Korrelation mit dem wahren ≥ 0,99998, Amplitude im Median 6 % zu hoch (erlaubt 0,8–1,25). Tiefe nicht verschlechtert (Vp −0,45 %, Vs +0,18 %). Ein Lauf je Arm, synthetisch, rauschfrei. |
| P-4 | **Integriert 7.12. (PR #154, `d1cc63a`), mit begrenztem Anspruch (E-28):** Die exakte visko-PSV-FWI (L=1, CPML, CPU seriell und MPI, eine GPU mit CUDA) rechnet mit `FD_ORDER` = 8 zusätzlich zu 4. Kein neuer Record. Beansprucht sind nur Holberg-Koeffizienten mit `MAX_RELATIVE_ERROR` = 1 (0,1 %); Taylor-Koeffizienten laufen, sind aber nicht beansprucht. Bauweise wie geplant (E-9): Die Ableitungen im exakten Pfad sind ein Baustein mit der Halbordnung als Parameter, die Transponierte dieselbe Summe mit vertauschten Rollen; CUDA mit einem Kern für beide Ordnungen. Freie Oberfläche (Record 170) mit voller Ordnung 8: vier Geisterzeilen statt zwei; die Geisterwerte von vy werden durch S = hc₁ + 3 hc₂ + 5 hc₃ + 7 hc₄ geteilt, damit die Differenz an der Oberfläche die gelöste Dehnung genau wiedergibt. FD4 teilt nicht und bleibt unverändert. Der MPI-Austauschpuffer der Rückwärtsrechnung wächst mit der Ordnung (FD4 5 Zeilen, FD8 9). Die Stabilitätsprüfung kennt die Ordnung: FD8 erlaubt das 0,88-Fache des FD4-Zeitschritts. **Verhaltensänderung:** Ein FWI-Deck mit `FD_ORDER` = 8 in diesem Rahmen nimmt jetzt den exakten Pfad und mit `FREE_SURF` = 1 die exakte Oberfläche; seine Ergebnisse weichen von früheren Versionen ab, einen Schalter zurück gibt es nicht. Außerhalb des Rahmens läuft wie bisher der alte Pfad. Vertrag: `docs/psv_p4_fd8.md`. **Gezeigt:** FD4 bytegleich zum Stand davor (CPU 13 Fälle, CUDA 4), Laufzeit FD4 unverändert (Verhältnis 1,021 / 1,000); FD8 Punktprodukttest 1,8 · 10⁻⁷ ohne und 3,4 · 10⁻⁸ mit Oberfläche; Gradient gegen zentrale Differenzen höchstens 0,58 % ohne und 0,21 % mit Oberfläche (Toleranz 2 %); 1×1 gegen 2×2 Prozesse bytegleich; CPU gegen CUDA bytegleich; unabhängiger Review. **Dispersions-Referenzfall** (vor der Umsetzung eingefroren): FD8 erfüllt alle drei Kriterien, Phasenfehler bei 4 Punkten pro Wellenlänge unter 0,02 % gegen 0,5–0,6 % mit FD4. **Verfehlt:** Kriterium (i) (gemessen gegen vorhergesagt) in vier FD4-Läufen bei 4 und 6 Punkten pro Wellenlänge. Dieselben Abweichungen entstehen, wenn das Messverfahren auf rechnerisch erzeugte Pulse ohne das Programm angewandt wird; sie gehören also zum Messverfahren bei stark verformten Pulsen, nicht zum FD4-Kern. Test und Schranken sind unverändert; der Fall liegt in der erweiterten Testauswahl. **Nicht gezeigt:** Quellsignalschätzung (P-3c) und Datenauswahl (P-3b) zusammen mit FD8; Quelltypen 2–4 auf CUDA; ein Nutzen für das rekonstruierte Modell. Es folgt der Kontakt (P-5). | **B3-S2 bei 5 Hz (6./7.12.), Kriterien vorab festgelegt; K1 verfehlt, K2 und K3 erfüllt.** Drei Arme mit einer Frequenzstufe und 15 Iterationen: A = FD4 auf 10 m, B = FD8 auf 10 m (nur berichtet), C = FD8 auf 20 m; Referenzdaten mit FD8 auf 5 m. K1, Spurfehler des Startmodells: C 0,5851 gegen A 0,5825, verlangt C ≤ A — knapp verfehlt (Faktor 1,0045). K2, Modellfehler am Ende: Vp 0,1549 gegen 0,1543, Vs 0,2342 gegen 0,2341, erlaubt das 1,05-Fache — erfüllt. K3, Kosten der Inversion: Rechenzeit 857 s gegen 10 352 s (0,083), Speicher 0,67 gegen 2,60 GiB (0,259), erlaubt 0,35 — erfüllt. Reiner Rechenfehler am wahren Modell gegen die Referenz: A 1,99 %, B 1,75 %, C 7,80 %. **Lesart:** FD8 auf dem doppelt groben Gitter hält die Inversionsgüte von FD4 bei einem Zwölftel der Rechenzeit und einem Viertel des Speichers, ersetzt FD4 bei der Datengenauigkeit aber nicht; das 20-m-Modell ist zudem ein geglättetes anderes Modell als die 10-m-Wahrheit. **Grenze des Falls:** In allen drei Armen sinkt die Zielfunktion um etwa zwei Drittel, der Modellfehler insgesamt aber nicht (Vp oben etwa 20 % besser, darunter leicht schlechter; Vs unverändert). K2 sagt deshalb nur, dass C nicht schlechter ist als A. Das betrifft die Einstellungen des Falls und alle Arme gleich, nicht FD8. Ein Lauf je Arm, synthetisch, rauschfrei. |
| P-5 | **Integriert 8.12. (PR #157, `2a906af`), mit begrenztem Anspruch (E-30):** Die exakte visko-PSV-FWI rechnet mit einem ebenen Kontakt Wasser/Festkörper (Meeresboden), wählbar über Record 184 (`FLUID_CONTACT` = 1); 185 und 186 bleiben ungenutzt. FD4 und FD8, `MODE` 0 und 1, mit und ohne freie Oberfläche, CPU seriell und MPI. Bauweise: nicht der A2-Abschluss, sondern die nach dem Vorschlag der Stufe 1 gewählte einfachere Fassung — Schubmodul im Wasser null, die Schubgröße an der Ecke null, sobald eine der vier Zellen Wasser ist, kein neuer Differenzenstern; Dämpfung im Wasser aus (Q-Dateien dort 0). Das Wasser bleibt in der FWI fest, Empfänger liegen im Festkörper. Vertrag: `docs/psv_p5_fluid_contact.md`. **Gezeigt:** mit Kontakt aus bitgleich zum Stand davor (CPU 21 Fälle, CUDA 4 Fälle); homogenes Wasser gegen eine unabhängige Akustikrechnung 1,4 · 10⁻⁶ (FD4) und 1,2 · 10⁻⁶ (FD8); Skalarproduktprobe 4 · 10⁻⁸ bis 2 · 10⁻⁷; Gradient gegen zentrale Differenzen über, auf und unter der Grenze, schlechtester Fall 0,24 % (eigene Stichprobe des unabhängigen Prüfers mit freier Oberfläche: 0,01 bis 1,8 %); Wasser-Gradienten für Vs, Qp und Qs exakt null; 1×1 gegen 2×2 Ränge bytegleich, auch mit dem Meeresboden an der Ranggrenze. **Referenzfall Scholte-Welle** (Wasser über Halbraum, ohne freie Oberfläche, vor jeder Kontaktausgabe eingefroren; die analytische Geschwindigkeit vom Prüfer unabhängig hergeleitet): Fehler der Phasengeschwindigkeit bei FD8 −0,757 / +0,021 / +0,208 / +0,254 / +0,256 / +0,225 % bei 10 / 15 / 20 / 25 / 30 / 40 Gitterpunkten je Wellenlänge. **Verfehlt und so geführt:** das Kriterium, dass der Fehler mit feinerem Gitter streng fällt. Lesart des Prüfers: richtig gekoppelt, aber an der Gleitfuge nur von erster Ordnung genau; ob der Fehler oberhalb von 40 Punkten weiter fällt, ist nicht gezeigt. **Leiter B3:** K1 verfehlt, K2 und K3 erfüllt (Zahlen bei B3). **Nicht beansprucht:** eine physikalische Prüfung mit freier Oberfläche über dem Wasser; CUDA mit Kontakt (wird mit Meldung abgewiesen); Druckaufnehmer; Topographie des Meeresbodens (P-6). **Folgepunkte:** Meldungen beim Einlesen von Record 184 (ein Wert wie 1,5 wird als 1 gelesen, wie bei 171–177; eine 184-Zeile ohne die Zeilen 175–183 wird still übergangen); CUDA mit Kontakt; ein Leitervergleich mit gleicher Werkzeugkette. | Punktprodukt und Gradient um die Grenze; Kontakt aus bitgleich; Referenzfall Wasserschicht über Halbraum (ein Kriterium verfehlt); B3 gerechnet, K1 verfehlt |
| P-7 | **Geparkt mit begrenztem Anspruch (Entscheidung der Ownerin vom 11.12.; erkundend 9.–10.12., Basis `f694c62`, kein Programmcode übernommen):** Untersuchung, warum der exakte Pfad auf B3 Vs in der Tiefe verschlechtert, während der Legacy-Arm Vs verbessert (K1 aus P-5). Kriterien K1–K4 vorab festgelegt (Vs gesamt mindestens +2,0 %, Vs tief nicht schlechter als −4,1 %, Vs flach mindestens +7,0 %, Kontrollmisfit höchstens 0,439); kein Arm erfüllt alle. Vs-Verbesserung gesamt / tief / flach und Kontrollmisfit: Legacy +7,1 / −2,1 / +37,8 % und 0,228; exakter Pfad mit Vorkonditionierer −3,5 / −12,8 / +7,5 % und 0,439; ohne Vorkonditionierer −0,1 / −4,1 / +3,9 % und 0,512; mit halbem Exponenten des Vorkonditionierers (Versuchsrecord, nicht integriert) −1,8 / −9,1 / +6,1 % und 0,457; mit dreifacher Startschrittweite −3,5 / −15,5 / +13,3 % und 0,390; ohne L-BFGS −0,5 / −5,3 / +4,9 % und 0,542. **Befunde:** Am Startmodell stimmen die Gradienten beider Programme außerhalb der Zone am Meeresboden überein (Kosinus 0,91–0,96), in der Zone bis 520 m Tiefe nur zu 0,36–0,41. Die Liniensuche des exakten Pfads beginnt bei `EPS_SCALE`, halbiert nur und nimmt fast immer den ersten Versuch; größere Schritte verschieben den Gewinn aber nur von der Tiefe ins Flache. Zerlegt man den tiefen Vs-Fehler in Richtungs- und Längenanteil, entsteht der Verlust des exakten Pfads fast ganz aus der Richtung, beim Legacy-Arm aus der Länge. Im Vergleich am selben Zustand (Stufe 1, 20 Iterationen) schadet der L-BFGS-Schritt dem tiefen Vs-Band etwa viermal so stark wie der Gradientenschritt, ist in allen anderen Bändern aber besser; auch der Gradientenschritt allein verschlechtert die Tiefe. **Folge:** Ein Neustart des L-BFGS nach dem Winkel zum Gradienten wurde nach vorab festgelegter Regel bewertet und von der Ownerin geparkt (er läge nahe am reinen Gradientenverfahren und würde nach Abschätzung K1 und K3 verfehlen); der Vorkonditionierer-Exponent wird nicht integriert. Offen und nicht beauftragt: die Zone am Meeresboden und die Kopplung von Vp und Vs. **Abschluss (11.12.):** Die exakte PSV-FWI bleibt innerhalb ihrer geprüften Verträge im Programm verfügbar; die übrigen angenommenen Einzelnachweise bleiben bestehen. Für B3 ist bei den untersuchten Startmodellen, Frequenzen, Aufnahmegeometrien und Iterationszahlen keine dem Legacy-Arm gleichwertige Vs-Rekonstruktion nachgewiesen. Die ungünstige Richtung der tiefen Vs-Updates tritt auch ohne L-BFGS auf und wird durch L-BFGS verstärkt; eine Verbesserung allein über globale Schrittweiten-, Beleuchtungs- oder Neustartparameter ist nicht nachgewiesen. Die Zahlen aus Stufe 1 sind Einzelschritte entlang einer Trajektorie, keine Vorhersage eines anderen Inversionslaufs. Das Schrittweiten-Werkzeug ist zurückgestellt, der Winkel-Neustart wird nicht gebaut, K1–K4 bleiben unverändert, weitere Parameter-Scans entfallen. Wiederaufnahme nur mit einer begründeten neuen Hypothese zu Parameterempfindlichkeit, Parameterkopplung oder räumlicher Gewichtung der Suchrichtung. | B3 mit den Kriterien K1–K4: von keinem Arm erfüllt |
| P-6 | **Topographie und variabler Meeresboden** (Owner-Anforderung vom 21.11., wichtig): Landdaten mit Geländerelief und nicht ebene Meeresböden im exakten Pfad. Vorab eine Sandbox zur Methodenwahl, siehe unten. | Referenzfall mit geneigter und gestufter Oberfläche gegen eine unabhängige Lösung; Gradient gegen zentrale Differenzen; Landmodell mit Relief |

P-1 ist das wichtigste Einzelpaket der Roadmap. Es macht aus einem
verifizierten Ein-Schuss-Demonstrator eine benutzbare FWI.

**Gefilterte Zielfunktion (E-7).** Für P-1 gilt Köhns `TIME_FILT`-Semantik:
Der Stufenfilter B wirkt einmal auf das Quellsignal und einmal auf die
eingelesenen beobachteten Daten. Zielfunktion je Stufe:
Φ(m) = ½ Σ_s ‖F_s(m; B·s) − B·d_s‖². Der bestehende exakte Adjoint liefert
dafür bereits den exakten Gradienten; eine Filter-Transponierte ist nicht
nötig. Wirkt später ein Operator im Datenraum (Zeitfenster T, Offset-Maske M in
S-2), lautet die Zielfunktion ½ Σ_s ‖M T (F_s − B·d_s)‖² mit der Reihenfolge
Filter, Fenster, Maske, und die Adjoint-Quelle enthält (M T)ᵀ(M T) angewandt
auf das Residuum. Filterung des Quellsignals und Filterung im Datenraum sind
verschiedene diskrete Experimente und werden nicht stillschweigend getauscht.

**Präzisierungen nach der Prüfung des Legacy-Codes (E-14), für PSV und SH gleich.**

- *Letztes Zeitsample:* Köhns Filterroutine erreicht das letzte Sample jeder
  Spur nicht. In einem kleinen SH-Testfall mit 12-Hz-Tiefpass trug dieses
  eine ungefilterte Sample rund 80 % der Zielfunktion. Die Filterroutine
  bleibt unverändert; bei aktivem `TIME_FILT` geht das letzte Zeitsample aber
  weder in die Zielfunktion noch in die Adjoint-Quelle ein. Ohne Filter
  ändert sich nichts.
- *Vergleich mit Köhn:* Der Misfit wird für beide Programme mit derselben
  Auswertung ohne das letzte Sample gemessen. Köhns internes J enthält das
  Artefakt weiter und wird nicht direkt übernommen.
- *Zeitfenster:* Immer um die Zeiten der Pickdatei (`TIMEWIN` = 1); ein
  konstantes Fenster entsteht über eine Pickdatei mit gleichen Zeiten.
  `TIMEWIN` = 2 bleibt im exakten Pfad abgewiesen. `TWIN-` und `TWIN+` sind
  Zeiten in Sekunden als Abstand zum Pick: volles Gewicht zwischen
  Pick − `TWIN-` und Pick + `TWIN+`, davor und danach Gauß-Abfall mit `GAMMA`
  (Form aus der DENISE-layerstrip-Fassung der Ownerin von 2021). Im
  Legacy-Pfad wirkt `TWIN-` weiterhin nicht.
- *Fenster im Gradienten:* exakt, also mit dem Quadrat des Gewichts. Köhns
  Adjoint-Quelle gewichtet nur einfach und passt damit nicht zu seiner
  eigenen Zielfunktion; das wird im exakten Pfad nicht übernommen.
- *Später:* Eine Korrektur des Filter-Versatzes für alle Pfade wäre ein
  eigenes Bugfix-Paket, weil sie die Bitgleichheit zu Köhn aufhebt.

**Reihenfolge und Bauweise nach K-6 (E-9, E-10).** FD8 kommt vor dem
Wasserkontakt. Beides wird über einen begrenzten Umbau eingeführt: Die
räumliche Ableitung im exakten Pfad wird ein austauschbarer Baustein, so dass
FD-Ordnung und Randabschluss Daten statt kopierter Code-Zweige sind und die
Transponierte einmal je Baustein hergeleitet wird. Das greift in den einzigen
verifizierten exakten PSV-Pfad ein; ohne Nachweis, dass FD4 danach bitgleich
rechnet, wird nichts gemergt. Der private Pfad bleibt Vergleichsrechnung für
den elastischen Grenzfall, nicht Träger und nicht Orakel; sein Jᵀ belegt nichts
für den Programmkern.

**Entwurfsauflage für P-4 und P-5.** Der Baustein darf einen ebenen
Abschluss in fester Gitterzeile nicht fest verdrahten. Er muss so angelegt
sein, dass die Lage der Grenzfläche später je Spalte variieren kann (P-6).

**Topographie (P-6).** Vor dem Bau klärt eine Sandbox von höchstens einer
Woche die Methode, zuerst für SH, weil der SH-Feldbenchmark B5 sie am ehesten
braucht. Kandidaten: (i) Vakuum-Formulierung über die Materialmittelung, deren
Adjoint aus den vorhandenen Materialabbildungen folgt; (ii) Bildmethode auf
gestufter Oberfläche; (iii) gekrümmtes oder vertikal gestrecktes Gitter;
(iv) eingebettete Randbedingung. Kriterien: Genauigkeit der Oberflächenwellen
je Gitterpunkte pro Wellenlänge, exakter Adjoint mit vertretbarem Aufwand,
MPI- und GPU-Tauglichkeit. Ob das SH-Feldprofil Relief hat, legt fest, ob
die SH-Topographie vor S-5 fertig sein muss. Vorläufige Rangfolge nach dem
externen Audit vom 22.11.: (i) nur als Negativkontrolle, (ii) als Basislinie,
(iv) als bevorzugter Kandidat, (iii) als langfristige Option.

**Offene Punkte aus K-6.**

- *Fluidzellen im exakten Pfad:* Die Gradientenabbildung teilt durch μ² der
  Zelle; für Zellen mit Vs = 0 wäre das 0/0 (Lesebefund, nicht ausgeführt).
  P-1 prüft das Verhalten früh und repariert es nicht selbst; bis P-5 rechnet
  B3 ohne Wasserschicht oder mit fester, aus der Inversion ausgenommener
  Wasserschicht.
- *Dichteversatz an der Grenzfläche (Zeilen 22/23 der privaten Modelle):*
  Ob Konvention oder Fehler, ist ungeklärt. Wird vor P-5 lesend an den
  Modelldateien geprüft, bevor B3-Datenbanken neu erzeugt werden (E-11).
- *`abs()`-Wächter im CPML-Profil (`PML_pro.c`):* bleibt im Legacy-Pfad
  unverändert, damit die Bitgleichheit zu Köhn hält, und wird dokumentiert.
  Ein korrigiertes Profil nur für die exakten Pfade kommt frühestens mit P-4,
  nicht während P-1 läuft (E-12).
- *Privater Pfad im Strang Abbildung:* Als Erweiterung des M9-Born-Operators
  wäre er der günstige Weg zu elastischer RTM/LSRTM mit Wasserschicht und
  FD8. Zu bewerten, wenn A-1 ansteht.

### Strang Abbildung — RTM → LSRTM → RFWI auf einem Operator

Das Innenproblem der Reflexions-FWI ist eine LSRTM. Die drei Stufen bauen
deshalb aufeinander auf und laufen alle auf dem M9-Born-Operator.

**Geltungsbereich.** Der M9-Born-Operator ist **elastisch**, FD4, in (λ, μ)
bei fester Dichte. Die exakte PSV-FWI des PSV-Strangs ist **viskoelastisch**
in (Vp, Vs, ρ, Qp, Qs). J und Jᵀ des M9-Operators sind nicht die Ableitung des
viskoelastischen Forwards. A-1 bis A-3 sind deshalb ausdrücklich eine
**elastische** RTM/LSRTM/RFWI mit fester Dichte und eigenem elastischem
Zielfunktional: Hintergrundmodellierung, Born-Linearisierung und reduzierter
Gradient beziehen sich auf denselben M9-Graphen. Der elastische Hintergrund
wird nicht mit dem visko-PSV-Gradienten verkettet. Eine viskoelastische RFWI
braucht einen zum visko-Forward passenden Born-Pfad und ist ein eigener,
späterer Integrationsschritt (nach I-3).

| Paket | Fähigkeit im Programm | Nachweis |
|---|---|---|
| A-1 | **Integriert 1.12. (PR #138, `6285cc3`), mit begrenztem Anspruch:** Für die elastische PSV-Migration auf M9 (`MODE=2`), einzeln wählbar über die Records 150–153: quellseitige Beleuchtungskompensation, Bild / (W + ε) mit W als Energie der Dehnungsraten des Hintergrundfelds über alle Schüsse und ε = 0,1 × Median von W (`RTM_ILLUM`, `RTM_ILLUM_EPS`); Impedanz-Bilder nach der Kettenregel bei fester Dichte (`RTM_IMAGE_IMPEDANCE`); Laplace-Filter des Bildes (`RTM_IMAGE_LAPLACE`). Auf CPU, MPI, Checkpoint/Replay, mit freier Oberfläche, eingeschränktem Fluid und CUDA. J und Jᵀ unverändert; mit Schaltern aus bitgleich, das Rohbild bleibt erhalten. Vertrag: `docs/abb_a1_rtm.md`. **Anspruch:** funktionsfähige Bildkompensation mit besserer Bildlokalisierung und besserem Tiefenausgleich; eine amplitudentreue Rekonstruktion ist nicht nachgewiesen. **Berichtigung gegenüber der früheren Fassung dieser Zeile:** Bei fester Dichte ist das Impedanz-Bild nur eine Umparametrisierung (im homogenen Hintergrund ein skaliertes λ-Bild) und unterdrückt langwellige Artefakte nicht; das leistet nur der Laplace-Filter, der auch hohe Wellenzahlen verstärkt. Die Kompensation ist quellseitig und keine Näherung der Hesse-Diagonale. **Verfehlt und so geführt:** der erste Reflektorfall R-1 (zwei Stufen; Bildort und Amplitude), im zweiten Fall R-2 das Amplitudenverhältnis (0,662 statt mindestens 0,67), auf B4 die beiden Kriterien zum Tiefenausgleich. | R-2 (zwei dünne Schichten, ein Punktstreuer): Sichtprüfung der Ownerin und Bildort erfüllt, Amplitude knapp verfehlt; B4: drei von fünf Kriterien erfüllt (Zahlen bei B4) |
| A-2 | **Integriert 3.12. (PR #142, `7892174`):** LSRTM für die elastische PSV-Abbildung auf M9 (`MODE=2`), Records 154–163: vorkonditioniertes CGLS auf ½‖W(J δm − d)‖² mit fester Schrittzahl (`LSRTM_ITER`), Bild in (δλ, δμ) bei fester Dichte und Datenrest je Schritt; Reflexionsdaten als Differenz zu den Hintergrunddaten (`RTM_DATA_RESIDUAL`, auch für die RTM aus A-1); Vorkonditionierer aus der Beleuchtungskarte, gemeinsam oder getrennt für λ und μ (`LSRTM_PRECOND`, `LSRTM_PRECOND_EPS`); Empfänger-Taper des Bildes (`RECTAPER_RADIUS`, `RECTAPER_FLOOR`); Top-Mute vor dem Ersteinsatz der Hintergrunddaten mit Verschiebung und Rampe (Records 160–163). CPU seriell und MPI, CUDA mit voller Speicherung. J und Jᵀ unverändert; mit Schaltern aus bitgleich zum Stand davor. Vertrag: `docs/abb_a2_lsrtm.md`. **Gezeigt:** Punktprodukttest mit Taper, Datenrest und Mute (6 · 10⁻⁵); jede Iterierte gegen eine unabhängige CGLS-Rechnung (10⁻⁶ relativ); alle vorab festgelegten Kriterien im kleinen Fall R-2 und auf B4. **Nicht beansprucht:** Konvergenz über 10 Schritte hinaus; ein besseres Bild als A-1 nach Laplace-Filter; getrennte Karten und ein bewertetes μ-Bild auf B4; MPI mit mehreren Kacheln auf B4. | R-2 (ein Reflektor, 2.12.): Datenfunktional 0,214 → 0,0037, Amplitudenverhältnis 0,859 gegen 0,662 bei A-1, Lage erfüllt. B4: alle vier Kriterien erfüllt, Datenfunktional nur auf 82,5 % (Zahlen bei B4) |
| A-3 | **Stufe 1 integriert 5.12. (PR #146, `4e0eb79`), mit begrenztem Anspruch:** Elastische RFWI v1 auf M9 mit fester Dichte, Formulierung nach E-25 (ersetzt E-8): Die Reflexionsdaten d_R = d − F(m_Start) und die Gewichte werden einmal gebildet und bleiben fest; gemeinsames Funktional E(Hintergrund, Bild) = ½‖W(J(m) M y − d_R)‖². Je Zyklus: Bild mit wenigen CGLS-Schritten, warm gestartet; exakter Gradient nach dem Hintergrund am festen Bild; Armijo-Liniensuche am festen Bild mit einfachem Gradientenschritt; Prüfung nach erneuter Bildschätzung. Kein L-BFGS über Bildwechsel, kein impliziter Term. Records 164–168 (`RFWI_ITER`, `RFWI_SMOOTH`, `RFWI_PARAM`, `RFWI_STEP`, `RFWI_CGLS`), 169 frei. Stufe 1: nur CPU, seriell; freie Oberfläche, FD8 und mehrere Prozesse werden abgewiesen. **Anspruch:** Die RFWI ist im Programm wählbar, der Gradient ist exakt und das Funktional steigt nie; eine ausreichende Korrektur des Hintergrunds wird nicht behauptet. Der Gradient ist vom unabhängigen Prüfer mit eigener Differenzenrechnung bestätigt (relativ 7,5 · 10⁻⁵; ohne einen der beiden Zusatzterme 33 % und 107 % daneben). Ein vorhandener Record 164–168 ohne Zahl wird mit Meldung abgewiesen; die Grenzen des Einlesens stehen in `docs/abb_a3_rfwi.md`. Referenzfall (ein Reflektor, Kriterien vorab festgelegt): erfüllt. **Kleiner Fall R-3** (Linse −10 % über zwei Reflektoren, 12 Schüsse, 8 Zyklen, Kriterien vorab festgelegt): Der Laufzeitfehler am oberen Reflektor sinkt von 5,36 auf 4,48 ms (−17 %). **Verfehlt und bleibt verfehlt:** verlangt war höchstens die Hälfte (2,68 ms). Erfüllt: Verbesserung mindestens das Dreifache der Drift der Nullkontrolle (0,886 gegen 0,783 ms, knapp und nur für diesen Endpunkt), Drift 0,26 ms, Funktional steigt nie. **Untersuchung des langsamen Fortschritts (5.–7.12., alles EXPLORATORY, kein Programmcode geändert, R-3 und seine Kriterien unverändert):** Diagnoseläufe: Der Fortschritt stockt nach elf Zyklen (Laufzeitfehler zwischen 4,26 und 4,63 ms); weniger CGLS-Schritte je Zyklus sind schlechter, eine Glättung von 80 m ist besser (3,90 ms), reicht aber nicht. Profil entlang der wahren Linse: Bei 30 CGLS-Schritten aus dem Nullbild liegt das Funktional für die wahre Linse 78 % unter dem für das Startmodell; das Endmodell der Diagnose liegt nur 18 % über der wahren Linse, obwohl sein relativer Vp-Rest noch 0,799 beträgt (schwach, unentschieden). Vergleich bei festem Bild (R3-QN-01, zwei Blöcke mit je vier Hintergrundschritten): L-BFGS senkt das gemeinsame Funktional stärker als der steilste Abstieg (15,2 % gegen 9,1 %), verschlechtert aber den relativen Vp-Rest (0,799 → 0,943; steilster Abstieg 0,814). Die beiden Arme hatten verschiedene wirksame Schrittlängen. Lokaler Kopplungstest am selben Zustand: Passt man das Bild frei an die Datenänderung einer Hintergrundänderung an, bleibt nach 30 CGLS-Schritten für die geglättete Restfehlerrichtung eine rekursiv berechnete relative Restnorm von etwa 0,089 (Abstiegsrichtung 0,103); das kompensierende Bild wurde nicht gespeichert und der Rest nicht unabhängig nachgerechnet. Das ist starke explorative Evidenz für eine Kopplung von Bild und Hintergrund in diesem Zustand und mit freiem Bildraum, keine allgemeine Aussage zur Identifizierbarkeit oder zum Erfolg anderer Verfahren. **Folge (E-29, zwölftes externes Audit):** Die RFWI ist geparkt; ein Gauß-Newton-Schritt bei festem Bild, L-BFGS und Stufe 2 (CUDA, B4) werden nicht gebaut. RTM und LSRTM werden unabhängig davon weiterentwickelt. | Gradient gegen zentrale Differenzen, Punktprodukttest, bitgleich mit Records aus; Referenzfall; R-3 mit Nullkontrolle. B4 nicht als voller Lauf, sondern zuerst als Pilot mit fester Schussteilmenge und wenigen Zyklen (neuntes Audit) |
| B4-W | **Stufe 2 integriert 9.12. (PR #159, `8408dc2`), Anspruch „Werkzeug im Programm":** Für RTM/LSRTM auf M9 (`MODE=2`), wählbar über die Records 187–195: ein festes Datenfenster (187–193: Zeitrampe nach dem Ersteinsatz, Offsetband mit Rampen, offsetabhängige Verschiebung mit Deckel), das als Datengewicht W in der CGLS wirkt; Kontrollschüsse (194), die aus Bild, Beleuchtung und Schrittweite herausbleiben und deren Datenfehler mitgeführt wird; QC-Gather (195) mit Gewicht, Hintergrund F(m₀) und Born-Daten des Endbilds. Operator, Ränder und Material sind unverändert. Vertrag: [abb_b4w_window.md](abb_b4w_window.md). **Keine Aussage zur Bildqualität;** die Bilder mit den Fenstern A (Offsets bis 2 km, 500 m Rampe) und B (Mute, der mit dem Offset tiefer greift) folgten in Stufe 3 (10.12.): Der Datenrest im Fenster fällt von 0,99 auf 0,71, die vorab festgelegte Schwelle 0,60 ist verfehlt (Zahlen bei B4). | Mit Fenster aus bytegleich zum Stand davor: CPU seriell und MPI in 7 Fällen auf dem Kandidaten; CUDA in 4 Fällen und ein B4-Kontrolllauf mit 100 Schüssen (34 Dateien) vor dem Merge von P-5 gemessen, der in drei gemeinsamen Dateien nur den Teil zu Record 184 hinzufügte. Fenstergewicht gegen eine unabhängige Rechnung höchstens 2,4·10⁻⁸, MPI gleich seriell; Skalarprodukt ⟨W J x, y⟩ gegen ⟨x, Jᵀ W y⟩ höchstens 2,1·10⁻⁷; CGLS gegen einen unabhängigen FP64-CGLS im Datenfehler bis 1,1·10⁻⁶. Unabhängige Durchsicht: bestanden mit Hinweisen. **Anlass (Stufe 1, Daten-QC, erkundend):** Vom Datenrest der LSRTM auf B4 (82,5 %) liegen 79 % der gewichteten Datenenergie bei Offsets über 2 km, vor allem Tauch- und Refraktionswellen kurz nach dem Mute; bei Offsets bis 2 km senkt die LSRTM den Rest nicht. **Offen:** CPU und CUDA unterscheiden sich bei Daten der Form d − F(m₀) um etwa 2,8·10⁻³ (FP32-Auslöschung, auch ohne Fenster, aus A-2), zu beachten bei der Deutung der Stufe 3; ein A-3-Einlesetest stürzte in einem lokalen Lauf einmal ab und ließ sich nicht wiederholen (Ursache offen); ein Deck, das 187–195 setzt und 185–186 weglässt, verschiebt die Werte; die Doku nennt einen gehaltenen Gather je QC-Schuss, es sind drei. |
| A-4 | SH-Born-Tangente im SH-Kern und SH-RFWI mit demselben Treiber | Reflektor+Linse-Test aus dem Prototyp, dann LVZ und Hohlraum |
| A-5 | SH-RTM/RFWI auf dem Feldprofil | B5 |

**Sandbox vor A-3 (RFWI-SANDBOX-01, 21.11.2026, EXPLORATORY).** Der
Python-SH-Prototyp hat den Reflektor+Linse-Fall als Inversion gerechnet
(73×81 Knoten, eine Geometrie, rauschfrei, gleicher Löser für Daten und
Inversion). Ein Nachlauf mit gleichem Optimierer auf beiden Seiten
(RFWI-SANDBOX-01b) hat den ersten Befund abgeschwächt. Laufzeitfehler des
Hintergrunds in ms, Start 0,273, je 12 Hintergrundschritte:

| Formulierung, Optimierer | Linsenfall | Nullkontrolle | Datenmisfit (relativ) |
|---|---:|---:|---:|
| Variable Projektion, L-BFGS | 0,038 | 0,017 | 2e-5 |
| Variable Projektion, steilster Abstieg | 0,050 (schwankt 0,016–0,058) | 0,026 | 6e-5 |
| Alternierend, steilster Abstieg | 0,055 | 0,054 | 6e-4 |
| Alternierend, L-BFGS (Speicher je Bild geleert) | 0,129 | 0,049 | 7e-4 |

Beide Formulierungen bauen rund 80 % des Laufzeitfehlers ab. Mit steilstem
Abstieg auf beiden Seiten ist der Laufzeitfehler im Linsenfall praktisch
gleich; der Vorsprung der variablen Projektion im ersten Lauf kam zum Teil vom
L-BFGS. Für die variable Projektion sprechen danach: eine Drift in der
Nullkontrolle, die halb bis ein Drittel so groß ist, ein 10- bis 30-fach
kleinerer Datenmisfit, ein festes Zielfunktional mit prüfbarem Gradienten
(Übereinstimmung mit zentralen Differenzen auf 10⁻⁹; ohne impliziten Term 40 %
daneben) und die Verträglichkeit mit L-BFGS, das der alternierenden Form
schadet. Dagegen steht die zwei- bis dreifache Rechenzeit je Schritt. Die
konventionelle FWI senkt auf reinen Reflexionsdaten den Misfit um drei
Größenordnungen, ohne den Hintergrund zu verbessern. Je Variante lief nur ein
Lauf; Unterschiede von 0,01 ms liegen in der Schwankung zwischen Schritten.
Folgerungen für A-3:

1. Maßstab ist die reduzierte Zielfunktion (E-8): Ein Hintergrundschritt gilt
   nur, wenn der Datenfehler mit neu geschätztem Bild gefallen ist. Eine
   Mischform (Schritt wie alternierend, dann Bild neu schätzen und Schritt
   prüfen) erreichte im Testfall das Niveau der variablen Projektion mit
   L-BFGS (0,037 ms, Nullkontrolle 0,020 ms) bei 13 Bildschätzungen für 12
   Schritte.
2. Der implizite Term war im Testfall klein (2 bis 18 % des expliziten
   Anteils), weil innere und äußere Zielfunktion gleich waren. Bei
   verschiedenen Zielfunktionen lag er in den Prototyp-Tests bei 13 bis
   700 %; dort ist er Pflicht, und die Mischform ist dort nicht geprüft.
3. Die Nullkontrolle ist festes Prüfkriterium: Der Restfehler eines Verfahrens
   wird gegen seine eigene Drift im Kontrollfall gelesen.
4. Reflexionen legen die Laufzeit fest, nicht die Tiefenverteilung der
   Geschwindigkeit (der Geschwindigkeitsfehler im Zielbereich unterscheidet
   sich zwischen den Verfahren nicht). Regularisierung oder Skalentrennung
   zwischen Bild und Hintergrund ist vor dem Bau von A-3 festzulegen.

**Stand 3.12.:** Nach dem neunten Audit gilt für A-3 die alternierende Form
mit Bildprüfung (E-25). Die Befunde der Sandbox bleiben bestehen; die
variable Projektion ist als gezieltes Folgepaket vorgesehen. Grund der
Änderung: Mit wenigen CGLS-Schritten ist das Innenproblem nicht gelöst
(auf B4 bleiben nach 10 Schritten 82,5 % des Datenfunktionals), der
Gradient der reduzierten Zielfunktion wäre dann nicht konsistent, und jede
Probe der Liniensuche bräuchte eine neue Bildschätzung.

### Integrationsstände

| Stand | Inhalt | Schätzung |
|---|---|---|
| I-1 | Phase 0, S-1, S-2, P-1, P-2. Neues Cluster-Testpaket mit Parameterdateien für B1–B3. | 3–4 Wochen |
| I-2 | S-3, S-4, P-3, A-1, A-2. | weitere 4–5 Wochen |
| I-3 | P-4 (FD8), A-3, A-4, S-5. | weitere 5–7 Wochen |
| I-4 | P-5 (Wasserkontakt, ebener Meeresboden), P-6 (Topographie, variabler Meeresboden), A-5, danach Anisotropie (VTI vor TTI). | offen |

## 6. Forschungsaspekte mit Aussicht

Jeweils an ein Paket gebunden, damit sie im Programm landen.

- **Exakter visko-Adjoint als Alleinstellung** (P-1). Qp/Qs-Inversion mit
  physikalischem Q steht mit P-1 zur Verfügung. Q-kompensierte RTM und LSRTM
  wären mit einem exakten visko-Adjoint stabil formulierbar, ohne die
  instabile Amplitudenverstärkung üblicher Q-RTM; sie setzen aber einen
  viskoelastischen Born-Pfad voraus, den es noch nicht gibt (nach I-3).
- **A2-Fluid/Festkörper-Abschluss** (P-5). Der private Befund (tiefer Vs-Fehler
  −10,6 % statt −1,1 %) ist ein eigenständiges, publizierbares Ergebnis.
- **Mehrparameter-Kopplung** (P-2). Die Diagnose vom 2.11. zeigt 49 %
  Vp-Blockanteil in der Vs-L-BFGS-Richtung. Kandidaten: Block-Vorkonditionierung
  je Parameterklasse, Ip/Is/ρ-Parametrisierung, später abgeschnittenes
  Gauss-Newton (der private GN/LSQR-Code ist dafür wiederverwendbar).
- **Skalentrennung in der RFWI** (A-3). Geschwindigkeit für die Kinematik,
  Impedanz für die Reflektivität (Zhou, Brossier, Operto, Virieux 2015);
  Pseudozeit-Formulierung, damit Reflektoren beim Hintergrund-Update konsistent
  bleiben (Plessix 2013); laufzeitartige Misfits (Korrelation, dynamisches
  Matching) für den Tomographieanteil, weil auch L2-RFWI Zyklen überspringt.
- **Hohlraum und Lockerungszone** (S-4, A-4). SH-RTM der rückgestreuten
  Love-Wellen lokalisiert den Streuer; die FWI rekonstruiert danach die glatte
  LVZ. Für den Hohlraum selbst: TV-Regularisierung oder Level-Set statt
  glatter Updates.
- **Felddaten-Robustheit** (S-3, S-4). Quellunabhängige Misfits
  (Faltung mit Referenzspur), Graph-Space Optimal Transport für
  oberflächenwellendominierte Landdaten.

## 7. Geparkt

Nicht verworfen, aber erst nach I-3 wieder zu bewerten:

- Taylor8-Zertifizierungslinie nach T1a (REAL-06B, ZMR, Case-3-Folgen, R2/R3).
  Wiederaufnahme nur über P-4: als FD8-Option der Programmkerne mit wählbaren
  Koeffizienten (Taylor oder Holberg), wenn B3/B4 Dispersion oder Kosten als
  Engpass zeigen. Der T1a-Code für J/Jᵀ wird dann wiederverwendet; die
  Einschließungskette wird nicht fortgesetzt.
- Intervall-Einschließungen und Referenzbanken für RFWI-C-FD4.
- K1-Nullmoden-Analyse, sofern P-5 den A2-Abschluss übernimmt.
- MPI-Overlap, Legacy-FD8-Ablösung (M9L-7), 3D, anisotrope FWI.
- Unsicherheitsquantifizierung und ML-Priors (Abschnitt 8).
- Inversion nach Q (Owner-Entscheidung vom 23.11.): vorerst nebensächlich. Q gilt
  als konstanter, für die Messung abgeschätzter Hintergrund und wird in den
  Benchmarks nicht aktualisiert. Befunde dazu, zur späteren Verwendung: Im
  ersten Schritt einer Stufe ist der Q-Schritt zu groß (Übersprechen, r7), in
  den folgenden zu klein (B1 mit falschem konstantem Start-Q, 23.11.: Q-Fehler
  nach 20 Vollband-Iterationen noch 98 % des Startfehlers bei richtiger
  Richtung). Ein falsches, festes Q kostet beim Vs-Modellfehler wenig (0,586
  gegen 0,575 mit freiem Q), beim Datenmisfit viel.

Historische HOLDs bleiben unverändert bestehen. Sie halten keine Arbeit dieser
Roadmap auf, sperren aber weiterhin ihre ursprünglichen Aussagen und können
Voraussetzungen neuer Aussagen offen lassen:

| HOLD | Wirkung auf diese Roadmap |
|---|---|
| M9L-4G (GN, τ=0,0001, Line Search erschöpft) | Sperrt den eingefrorenen GN-Erfolg, nicht SD/L-BFGS in P-1/P-2. Bei Wiederverwendung des GN-Codes bleibt der HOLD sichtbar. |
| M9L-5P-P3 (relative Vollbildamplitude, 10 %) | Stammt aus dem privaten Taylor8-Pfad und belegt keinen Fehler des M9-FD4-Operators. Er zeigt aber, dass Bildamplituden nicht qualifiziert sind: A-1 braucht einen eigenen Amplituden- und Ortsnachweis. Ein J/Jᵀ-Punktprodukt oder ein gutes kompensiertes Bild ist kein nachträglicher P3-PASS. |
| REAL-02D (Dreischussbild unvollständig) | Kein Beleg für einen Operatorfehler, aber auch kein Mehrschuss-RTM-Nachweis für diesen Pfad. |
| Legacy Check 7 / A3.0 (FD8/L0-Adjoint, CPML) | Widerlegt weder den M9-FD4- noch den exakten visko-FD4-Pfad. Relevant für K-6, P-4/P-5 und jede Wiederverwendung des Legacy-FD8- oder CPML-Adjoints. |

## 8. Ausblick: aktuelle Forschungstrends

- **FWI-Imaging und Mehrparameter-FWI.** Die Industrie invertiert
  Geschwindigkeit und Reflektivität gemeinsam und nutzt das FWI-Reflektivitäts-
  bild als Alternative zur LSRTM, seit 2025 auch elastisch
  ([TGS, EAGE 2026](https://www.tgs.com/hubfs/Technical%20Library/EAGE%202026/MPEFWI_eage26_submit_main.pdf),
  [TGS, Elastic FWI 2025](https://www.tgs.com/articles/elastic-full-waveform-inversion-enhance-imaging-for-legacy-and-modern-acquisition)).
  Das entspricht dem Strang Abbildung (A-2/A-3). Die Quellen sind
  Herstellerangaben.
- **Land-FWI.** Offene Punkte sind schwaches Signal bei tiefen Frequenzen und
  die Quellsignalschätzung; „Dynamic Matching" stabilisiert die Updates
  ([TGS Land-MP-FWI, EAGE 2026](https://www.tgs.com/hubfs/Technical%20Library/EAGE%202026/EAGE_2026_MPFWI-land_firstdraft_f.pdf)).
  Elastische Landfälle kombinieren Tauchwellen-FWI mit Refraktions-/Reflexions-
  tomographie ([CGG](https://www.cgg.com/resources/technical-content/technical-abstract/elastic-fwi-application-land-data-set-middle-east)).
  Oberflächennah: Laufzeit- und Oberflächenwellen-Inversion als Start für
  elastische FWI ([Boise State, 2025](https://experts.boisestate.edu/en/publications/improving-resolution-of-near-surface-structure-imaging-based-on-e-2/)).
- **Misfits gegen Cycle-Skipping.** Graph-Space Optimal Transport für
  3D-elastische Landdaten ([HAL](https://hal.archives-ouvertes.fr/LJK/hal-02325580v1)),
  neue Transportmetriken für vorzeichenbehaftete Signale
  ([HV-Geometrie, arXiv 2025](https://arxiv.org/html/2505.01817v2)),
  erweiterte Formulierungen (Extended Source, WRI/ADMM).
- **Bayes und generative Priors.** Diffusionsmodelle als Prior oder
  Regularisierer und für Posterior-Sampling
  ([DiffusionInv](https://arxiv.org/html/2505.03138v1),
  [Posterior-Sampling, KAUST 2025](https://arxiv.org/html/2512.12797v1)).
  Interessant für Unsicherheitsangaben, setzt aber eine schnelle, robuste FWI
  voraus und ist deshalb geparkt.

## 9. Owner-Entscheidungen

Entschieden von der Ownerin am 2026-11-21.

| ID | Frage | Entscheidung |
|---|---|---|
| E-1 | Eine Operatorfamilie je Aufgabe (Leitplanke 5)? | Ja. Zunächst ein Weg je FWI/RTM; weitere Lösungen können später hinzukommen. Details nach K-6. |
| E-2 | Codex-Strang RFWI-C-FD4 schließen und Codex auf P-1 oder A-1/A-2 ansetzen? | Ja. |
| E-3 | Taylor8-Linie nach T1a ruhen lassen? | Ja. Wiederaufnahme nur über P-4 (Abschnitt 7). |
| E-4 | Welche Felddaten für B5? | SH-Profil der Ownerin. Für PSV bleibt Marmousi-II der Referenzfall. |
| E-5 | Leitplanken 2–4 als Arbeitsregel in `AGENTS.md` übernehmen? | Ja. |
| E-6 | Reihenfolge RFWI: PSV auf M9 zuerst, SH danach (A-3 vor A-4)? | Ja. |
| E-7 | Filterstelle für Frequenzstufen in P-1? | Köhns Semantik: Filter auf Quellsignal und beobachtete Daten (Strang PSV). |
| E-8 | Formulierung der RFWI in A-3? | Reduzierte Zielfunktion (variable Projektion) statt der am 10.11. gewählten alternierenden Form, auf Grundlage von RFWI-SANDBOX-01 und 01b. Präzisiert am 21.11.: Annahmeprüfung mit neu geschätztem Bild immer; impliziter Term als Schalter, Pflicht bei verschiedenen Zielfunktionen. |
| E-9 | Reihenfolge und Bauweise nach K-6? | FD8 (P-4) vor Wasserkontakt (P-5); begrenzter Umbau mit austauschbarem Ableitungsbaustein; der private Pfad wird nicht Träger. |
| E-10 | Genügt für den Wasserkontakt ein ebener Meeresboden? | Für das Benchmarking vorerst ja. Variable Meeresböden und vor allem Landdaten mit Topographie sind als eigenes Paket P-6 verlangt. |
| E-11 | Dichteversatz an der Grenzfläche? | Noch nicht entschieden; erst lesend klären. |
| E-12 | `abs()`-Wächter im CPML-Profil? | Legacy unverändert und dokumentiert; korrigiertes Profil nur für die exakten Pfade, frühestens mit P-4. |
| E-13 | Benchmark und CUDA-Build für P-1? | Festkörperfassung B3-S als PSV-Stufe der Leiter. `--fmad=false` wird Standard für die CUDA-Objekte des exakten PSV-Pfads, wenn der gemessene Laufzeitverlust höchstens 15 % beträgt; die Toleranz bleibt unverändert. Gemessen 4,3 %. Ergänzt am 23.11.: Der Build ohne FMA gilt für den ganzen geteilten CUDA-PSV-Kern, also auch für den allgemeinen visko-PSV-Forward auf der GPU. |
| E-14 | Filter-Spurende und Zeitfenster im exakten Pfad? | Letztes Zeitsample bei aktivem Filter aus Zielfunktion und Adjoint-Quelle; Vergleich mit Köhn entsprechend ausgewertet. Fenster nur um Picks, `TWIN-` als Zeit vor dem Pick mit Gauß-Flanke, Fenster exakt im Gradienten. |
| E-15 | S-2 integrieren, obwohl r7 das Kriterium K6 verfehlt hat? (22.11.) | Ja, mit begrenztem Anspruch: r7 bleibt nicht bestanden, K6 wird nicht umgedeutet. S-2 ist als Filter-, Fenster- und Mute-Funktion angenommen, ohne Aussage zur Q-Rekonstruktion. Ein Folgelauf mit festem Q in den gefilterten Stufen (r7b) ist Diagnose vor S-3, keine Merge-Bedingung; er hat am 22.11. alle Kriterien erfüllt, ändert die Bewertung von r7 aber nicht. Empfohlenes Stufenschema bis S-3: Q erst in der Vollbandstufe freigeben. Künftig getrennt und jeweils vorab festgelegt: Kriterien zur Fähigkeit und Kriterien zur Rekonstruktionsgüte. |
| E-16 | B3-S-Lauf und Vergleich mit Köhn für P-1? (22.11.) | Akquisition unterhalb der CPML, drei Stufen zu je höchstens 25 Iterationen, Kriterien vor dem Lauf eingefroren (Misfit sinkt je Stufe für Training und Kontrolle, Vs-Modellfehler sinkt, im oberen Tiefenband um mindestens 2 % des Startfehlers). Der Inversionsvergleich mit Köhn entfällt, weil sein Modellleser eine andere Dämpfung setzt und der Vergleich nichts aussagte; an seine Stelle tritt ein Forward-Vergleich bei gleicher Dämpfung mit vorab notierter Erwartung. |
| E-17 | Quellsignalschätzung S-3 und Reihenfolge im SH-Strang? (23.11.) | Variable Projektion: Das Quellsignal wird bei jeder Auswertung der Zielfunktion neu geschätzt, als gewichtetes Kleinste-Quadrate-Problem mit denselben Gewichten wie die Zielfunktion; Köhns einmalige Schätzung je Stufe bleibt als Schalter. Ein Signal je Schuss, begrenzte Länge als Parameter, Regularisierung als Teil der Zielfunktion. Nachweis auf B1 mit unbekanntem Signal, weil B2 im exakten Pfad rund 355 GB je Schuss bräuchte. Parallel ein Eingabepaket B1 mit falschem Start-Q, darin die Klassengewichtung für Q als Arm. K-5 (Checkpoint/Replay für SH) folgt direkt nach S-3, vor S-4; es ist Voraussetzung für B2 und für Felddaten. Das Signal kann in der Variante mit festem Signal je Stufe nur aus nahen Offsets geschätzt werden (`OFFSETC_STF`, Praxis der Ownerin). Ein robusteres Verfahren als die Wiener-Dekonvolution ist ausdrücklich gewünscht; der Schätzer im Zeitbereich ist der erste Schritt, der quellunabhängige Misfit (S-4) der zweite. Vp und Vs werden in den PSV-Benchmarks künftig unabhängig betrachtet. |
| E-18 | P-2b integrieren, obwohl die Qualifikation auf B3-S2-R1 verfehlt ist? (26.–29.11.) | Ja, mit begrenztem Anspruch: Die verfehlten Kriterien bleiben verfehlt und werden nicht umgedeutet; es gibt keinen Güte-Anspruch auf Marmousi2 und keinen gezeigten Nutzen von L-BFGS auf diesem Fall. Dazu entschieden: Die Bedingung vp/vs > 2/√3 wird an Probeschritten und Startmodell geprüft (Verstoß macht den Probeschritt ungültig, ein unzulässiges Startmodell wird vor der ersten Stufe abgewiesen); die exakte SH-FWI weist `OPT_BOUNDS` ab; der Kontrollfall wird nach dem Abbruch des ersten Laufs mit `STEPMAX` = 12 neu gerechnet, der erste Lauf bleibt verfehlt, und gewertet wird ein Blindlauf mit umgekehrtem Vorzeichen. |
| E-19 | P-2c integrieren, obwohl zwei Leiterkriterien verfehlt sind? (29./30.11.) | Ja, mit begrenztem Anspruch: Der Kontrollfall mit der neuen Regel und das Vp-Kriterium auf B3-S2 ohne L-BFGS bleiben verfehlt (E-15). Angenommen sind die Schalter, die benannten Stufenenden und die Bitgleichheit mit Schaltern aus; kein Anspruch auf mehr Robustheit oder bessere Modelle. Dazu entschieden: neue Ausgaben nur bei aktivem P-2c; `CONVERGED` bleibt reserviert; der Fall „alle Probeläufe nicht endlich“ bleibt als dokumentierte Grenze. |
| E-20 | Gegenmaßnahme zum Empfänger-Abdruck in B2-V1? (30.11.) | Kein gezielt lateraler Taper, weil bei echten Daten vorab nicht bekannt ist, wo aufgelöst werden soll. Ein Taper mit der Tiefe ist in Ordnung; er soll optional an der Topographie statt an der Modelloberkante beginnen. Ein optionaler Empfänger-Taper wird getestet. Paket S-T. Das Ergebnis von B2-V1 wird nicht umgedeutet. |
| E-21 | Dritter Implementierungsstrang? (30.11.) | Ja: je ein Strang für SH, PSV-FWI und Abbildung (RTM/LSRTM/RFWI auf dem M9-Born-Operator). Die Abbildung bleibt vorerst elastisch und auf PSV beschränkt. Pakete verschiedener Stränge reservieren ihre Record-Nummern vorab und werden nacheinander gelockt und gemergt. |
| E-22 | Verhältnis von Nachweisen und Weiterentwicklung? (30.11.) | Die Weiterentwicklung hat Vorrang. Keine kleinteilige Testoptimierung, um kleine Unterschiede zwischen dem alten Programm und den neuen Pfaden abzufangen; ein Vergleich mit Köhns Routinen ist kein Nachweis für neue Pakete. Das Integrations-Gate (Punktprodukt, Gradient, Regression gegen den vorigen neuen Stand, Leiterfall, ein unabhängiger Review, ein physikalischer Referenzfall bei Operatoränderungen) bleibt. |
| E-23 | Freie Oberfläche P-3: welche Randbehandlung, und welche Oberfläche rechnet die reine Vorwärtsrechnung? (1./2.12.) | Die M9-Oberfläche mit exakter diskreter Behandlung der Dämpfung, wie von Vorbereitungsbericht und achtem Audit übereinstimmend empfohlen; keine FWI auf M9; kein Vergleich mit Köhns Oberfläche. Für die reine Vorwärtsrechnung ein Schalter in der Eingabedatei (Record 170, Standard: Köhns Routine), mit der Option, den Standard später auf die neue Oberfläche umzustellen. Die Datenauswahl für PSV ist ein eigenes Paket direkt danach (P-3b). B3-S2-NEAR bleibt zurückgestellt. |
| E-24 | A-1, S-T und der rechte Rand von B2? (1./2.12.) | A-1 und S-T werden mit begrenztem Anspruch integriert; die verfehlten Kriterien bleiben verfehlt. Die Stabilisierung der Beleuchtungskompensation bezieht sich auf den Median. Nach A-1 direkt zur LSRTM, mit Abzug der Hintergrunddaten und Empfänger-Taper. Der rechte Rand von B2 wird zurückgestellt, bis Inversionen Schüsse über die ganze Auslage nutzen. Reihenfolge der Publikation am 2.12.: S-T, P-3, A-2. |
| E-25 | Formulierung der RFWI in A-3 nach dem neunten Audit? (3.12.) | Ändert E-8. Nur die Form mit festgehaltenen Reflexionsdaten und Gewichten, ohne Schalter für die andere Form. Alternierende Minimierung mit Bildprüfung: gemeinsames Funktional von Hintergrund und Bild, Bild mit warm gestartetem CGLS, exakter Gradient nach dem Hintergrund am festen Bild, Armijo-Liniensuche am festen Bild, einfacher Gradientenschritt; kein L-BFGS über Bildwechsel, kein impliziter Term. Die variable Projektion bleibt ein mögliches Folgepaket. Mit Warmstart ist die Bildprüfung von selbst erfüllt; sie fängt nur Rundungs- und Programmfehler. Nichtlineare FWI als Programmfähigkeit bleibt die viskoelastische; auf M9 gibt es keine FWI als Produktfähigkeit. |
| E-26 | P-3b integrieren, obwohl drei Leiterkriterien verfehlt sind? (3./4.12.) | Ja, mit begrenztem Anspruch: Die Kriterien zur Rekonstruktionsgüte auf PSV-FS-LAND-02 bleiben verfehlt (E-15); angenommen ist die Datenauswahl als Funktion mit konsistenter Zielfunktion und exaktem Gradienten. Dazu entschieden: Gewichte G1 und G2 fest je Stufe aus den beobachteten Daten; nach vier Prüfrunden zum Einlesen am Dateiende keine weitere Korrektur, der letzte Befund steht als bekannte Grenze im Vertrag, und das Urteil des Prüfers bleibt bestehen; die Fehlermeldung nennt den Fall. |
| E-27 | K-8 integrieren, obwohl das Kriterium zur Beschleunigung verfehlt ist? (3./4.12.) | Ja, mit begrenztem Anspruch: Schussgruppen sind wählbar und auf einem Knoten bytegleich; die Beschleunigung auf dem Testrechner bleibt verfehlt und wird nicht nachgebessert. Vorab festgelegt: Summation in fester Schussreihenfolge mit der Quellenergie je Schuss; Abweisungen; Leiterfall B2 mit 12 Schüssen. Der Leitervergleich beruht auf der ersten Iteration. Ein Laufzeitwächter kommt erst vor dem ersten Mehrknotenbetrieb. |
| E-28 | P-4 integrieren, obwohl ein Kriterium des Dispersions-Referenzfalls und das Leiterkriterium K1 verfehlt sind? (6./7.12.) | Ja, mit begrenztem Anspruch: FD8 ist wählbar und in sich geprüft; die verfehlten Kriterien bleiben verfehlt. Der Referenzfall bleibt unverändert (kein geänderter Prüfwert, kein neuer Lauf) und liegt in der erweiterten Testauswahl. Kriterium (ii) des Referenzfalls war vor dem Lauf ersetzt worden: FD8 bei 4 Punkten pro Wellenlänge höchstens 0,1 %, FD4 mindestens das Zehnfache. Die freie Oberfläche rechnet mit voller Ordnung 8. |
| E-29 | Wie weiter mit der RFWI nach den Untersuchungen zu R-3? (7.12.) | Die RFWI wird geparkt. A-3 Stufe 1 bleibt mit begrenztem Anspruch integriert; R3-b bleibt verfehlt, R-3 und seine Kriterien bleiben unverändert. Kein Paket für L-BFGS, eine geänderte Liniensuche, einen Gauß-Newton-Schritt bei festem Bild oder ein gekoppeltes Verfahren; Stufe 2 (CUDA, B4) bleibt angehalten. Der Abbildungsstrang arbeitet an RTM und LSRTM weiter (Datenprüfung, Reflexionsfenster, Offset-Teilbilder auf B4, später ein Hintergrund aus der FWI). Eine Wiederaufnahme der RFWI braucht einen neuen, vorab festgelegten Zwischenfall und eine eigene Owner-Entscheidung; Ansätze dafür (andere Bildparametrisierung, andere Datenauswahl, unabhängiger Hintergrund) werden gesammelt, nicht beauftragt. |
| E-30 | P-5 integrieren, obwohl ein Kriterium des Scholte-Referenzfalls und das Leiterkriterium K1 verfehlt sind? (7./8.12.) | Ja, mit begrenztem Anspruch: Der ebene Meeresboden ist wählbar, richtig gekoppelt und exakt adjungiert; die verfehlten Kriterien bleiben verfehlt. Referenz, Orakel und Schwellen bleiben unverändert. Gebaut ist die einfachere Fassung mit Schubmodul null statt des A2-Abschlusses; eine genauere Randbehandlung bleibt der bekannte Weg, falls die erste Ordnung an der Gleitfuge stört. Für die Leiter B3 gilt die zweite Fassung mit Daten des Legacy-Programms auf dem Rechengitter und dem Maß Vs gesamt. |

## 10. Externes Audit vom 21.11.2026

Ein externes Architektur- und Wissenschaftsaudit (Urteil: CONDITIONAL GO) hat
die Richtung bestätigt und Präzisierungen empfohlen. Die Ownerin hat sie als
Empfehlung behandelt und Folgendes übernommen:

- Kernwahl E-1 vorläufig bis K-6; K-6 vorgezogen und am selben Tag erledigt:
  Kernwahl bestätigt (Leitplanke 5, Phase 0).
- Filterstelle vorab von der Ownerin festgelegt statt vom Worker gewählt (E-7).
  Abweichend vom Audit-Vorschlag (Filter im Datenraum mit Transponierter) gilt
  für P-1 Köhns Semantik; die Datenraum-Formel gilt für Fenster und Maske.
- Integrations-Gate risikoadaptiv ergänzt, auf einen Referenzfall je Paket
  begrenzt (Leitplanke 4).
- Strang Abbildung ausdrücklich elastisch abgegrenzt.
- Wirkung der historischen HOLDs je Befund benannt (Abschnitt 7).
- Rolle „Project Coordination" in `AGENTS.md`.

### Audits vom 22.11.2026

Zwei weitere externe Audits (beide CONDITIONAL GO) begleiteten S-2 und P-1.
Übernommen:

- S-2 wurde nicht vor dem Lauf auf der Benchmark-Leiter gemergt; r7 lief auf
  dem offenen PR-Kopf mit vorab eingefrorenen Kriterien und einem Mute-Fall.
- Nach dem verfehlten K6: Integration nur durch ausdrückliche
  Owner-Entscheidung mit begrenztem Anspruch (E-15); Fähigkeit und
  Rekonstruktionsgüte künftig als getrennte Kriterien.
- Hypothesen zum Q-Übersprechen getrennt prüfen, nicht im selben Lauf mischen.
- Rangfolge der Topographie-Methoden und Stufung von P-4 (Strang PSV).
- Auftragspakete nennen vollständige, von einem Kommando ausgegebene Hashes.
- Beim Forward-Vergleich mit Köhn Relaxationsfrequenz, Quellsignal und
  Randschicht einzeln abgleichen; gleiches Q allein genügt nicht.

Nächster vorgesehener Audit-Zeitpunkt: wenn der B3-S-Lauf nach E-16
vorliegt, vor dem Content Lock für P-1.

### Audit vom 25.11.2026

Das fünfte externe Audit folgte auf den nicht bestandenen B3-S2-Lauf.
Übernommen:

- P-2 bleibt angehalten; zuerst eine Diagnose, kein neuer Durchgang mit
  geänderten Schwellen. Der SH-Strang läuft weiter.
- Die Entfernung der Legacy-Wellenfeldablage wurde getrennt von P-2
  integriert (PR #127).
- Vor einer Benchmark-Kampagne läuft künftig ein Vorablauf über eine ganze
  Stufe, nicht nur über wenige Iterationen.

Noch nicht entschieden, nach der Diagnose-Sandbox vorzulegen: Projektion auf
die Modellgrenzen statt Verwerfen des Probeschritts, eine gemeinsame
Normierung der Klassen mit festen Referenzskalen, eine spätere Freigabe von
Vs, die Bildung der L-BFGS-Paare.

### Audit vom 26.11.2026

Das sechste externe Audit (CONDITIONAL GO für P-2b) folgte auf die
Diagnose-Sandbox. Übernommen:

- Projektion auf die Modellgrenzen mit Armijo-Bedingung am tatsächlich
  ausgeführten Schritt; keine zweite Variante nach Köhns Regel.
- L-BFGS nimmt Zellen an aktiven Grenzen aus der Richtung und bildet seine
  Paare aus dem rohen Gradienten.
- Fähigkeit und Rekonstruktionsgüte als drei vorab getrennte Ansprüche;
  ein kleiner Kontrollfall zur Vs-Auflösung; Arme mit und ohne L-BFGS bei
  gleicher Grenzbehandlung.
- Der Prüfer rechnet den neuen Optimierer an kleinen Referenzproblemen
  selbst nach.
- Die feste, von den Daten abweichende Dichte wurde geprüft (Sandbox): Sie
  ist nicht die Ursache der schwachen Vs-Richtung.

Abweichend entschieden: Der L-BFGS-Speicher wird nicht bei jeder Änderung
der aktiven Grenzzellen geleert, sondern nur beim Rückfall auf die
Ersatzrichtung, weil in den Probeläufen fast jede Iteration einzelne Zellen
an die Grenze brachte.

Die Parameter für Taper und Maske folgen im SH- und im PSV-Strang Köhns
vorhandenen Records; die Records 136/137 des geparkten P-2-Kandidaten
entfallen, das dafür vorgemerkte SH-Abbruchpaket ebenso.

### Audit vom 29.11.2026

Das siebte externe Audit (CONDITIONAL GO) folgte auf die Integration von
P-2b mit begrenztem Anspruch. Übernommen:

- Keine neue vollständige B3-S2-Kampagne; zuerst eine kurze Diagnose zu
  Startmodell und Schrittweite (erledigt 29.11., Zahlen bei B3-S2).
- Die Liniensuche als eigenes Paket weiterentwickeln, mit der projizierten
  Armijo-Bedingung und ohne Wolfe-Bedingung (P-2c, integriert 30.11.).
- Ein Zwischenfall B3-S2-NEAR: dasselbe Modell mit kontrolliert näherem
  Vs-Start, eigenen vorab festgelegten Kriterien und einem Startzustand,
  der vorher nicht invertiert wurde. Noch nicht festgelegt.
- P-3 danach in zwei getrennten Schritten: erst die freie Oberfläche mit
  bekanntem Quellsignal und unabhängiger Randreferenz, dann die
  Quellsignalschätzung.
- Anspruch A von P-2b bleibt als nicht vollständig erfüllt geführt; die
  Verfügbarkeit von L-BFGS im PSV-Pfad ist keine Empfehlung, es zu
  aktivieren.

Das Audit hat keine eigenen Läufe gerechnet; die Rangfolge der Ursachen
für die schwache Vs-Rekonstruktion ist eine begründete Hypothese.

### Audit vom 30.11.2026

Das achte externe Audit begutachtete die Vorbereitung von P-3 (PASS WITH
RECOMMENDATIONS) und den Stand von A-1 (PARTIAL SUCCESS) und befürwortete
die drei parallelen Stränge. Übernommen:

- P-3 mit der M9-Oberfläche und der exakten diskreten Behandlung der
  Dämpfung; die Kerngleichung hat das Audit algebraisch nachvollzogen.
- Sollwerte des Rayleigh-Referenzfalls über die komplexe Wellenzahl
  (räumliche Phasengeschwindigkeit und räumliches Q), Phase über eine
  Regression über mehrere Empfänger, Gitterregel bei der höchsten genutzten
  Frequenz.
- Kein Lamb-Referenzfall, keine zusätzlichen MPI-Aufteilungen, kein
  Vergleich mit Köhns Oberfläche; CPU/CUDA-Bytegleichheit bleibt Ziel, ohne
  tagelanges Nachjustieren.
- Der Fehler in Köhns viskoelastischer Oberflächenroutine (Normierung mit
  der Quellfrequenz) ist am Quellcode bestätigt; der alte Pfad bleibt
  unverändert, die Grenze ist dokumentiert.
- Der Land-Leiterfall zeigt nur Randphysik und Funktion; der Nutzen für die
  Land-FWI wird erst mit Datenauswahl bewertet (P-3b).
- Festes Q je Messung bleibt die Linie. Bei Oberflächenwellen wird Q
  wichtiger: Q = 60 statt 30 ergibt nach zehn Wellenlängen eine um rund
  69 % zu hohe Amplitude. Empfohlen ist eine kleine Empfindlichkeitsprüfung
  nach P-3 (halbes und doppeltes Q, nur Vorwärts- und Gradientenrechnung);
  noch nicht beauftragt.
- A-1: kein dritter Reflektorfall, kein weiteres Drehen an der
  Stabilisierung; begrenzter Anspruch; danach möglichst direkt LSRTM.
  Empfängerseitige Beleuchtung, getrennte Karten für λ und μ und eine
  Abbildungsbedingung mit Dichte sind spätere Optionen.

Widersprochen hat das Audit der Erklärung der Koordination für das Bild des
ersten Reflektorfalls: Stufenstörung, Akquisition in der Randzone und die
vom Quellbereich bestimmte Stabilisierung sind plausibel, aber nicht einzeln
nachgewiesen; offen bleibt, warum 6,7 % der Datenenergie vor dem frühesten
Reflexionseinsatz liegen.

Nicht jede Kombination von Qp und Qs beschreibt ein passives Material; die
Aussagen zu P-3 gelten für den vom Programm geprüften Bereich.

### Audit vom 03.12.2026

Das neunte externe Audit (CONDITIONAL GO für A-3 nach methodischer
Revision) begutachtete die geplante Formulierung von A-3, den Stand von A-2
und das Ergebnis von PSV-FS-LAND-02. Übernommen:

- A-3 nur mit festgehaltenen Reflexionsdaten und Gewichten; auch diese Form
  ist eine nichtlineare Hintergrundinversion auf M9.
- Ein abgeschnittenes CGLS ist keine exakte variable Projektion. Erste
  Fassung ist deshalb die alternierende Minimierung mit einem Funktional,
  das in jedem Teilschritt nicht steigt; die variable Projektion folgt als
  eigenes Paket, wenn sie gebraucht wird (E-25).
- Kein vollständiger RFWI-Lauf auf B4 mit allen 100 Schüssen; zuerst ein
  Pilot mit fester Schussteilmenge und wenigen Zyklen.
- Die Speicherschätzung für die GPU aus A-2 ist ein Hauptspeicherwert; vor
  einer CUDA-Kampagne wird Speicher und Laufzeit kurz gemessen.
- P-3b mit begrenztem Anspruch ist vertretbar; der Nutzen der Datenauswahl
  ist auf LAND-02 nicht gezeigt. Empfohlen und noch nicht beauftragt: ein
  einfacherer Fall zwischen LAND-01 und LAND-02 mit getrennten Armen.
- Die drei Stränge laufen weiter.

Korrigiert hat das Audit eine Lesart der Koordination zu A-2: 82,5 %
verbleibendes quadratisches Datenfunktional entsprechen etwa 91 % der
Restnorm. Der Born-Operator erklärt auf B4 also deutlich weniger, als die
Zahl 82,5 % nahelegt; der Wert bei B4 ist entsprechend beschrieben.

Das Audit hat keine eigenen Läufe gerechnet.

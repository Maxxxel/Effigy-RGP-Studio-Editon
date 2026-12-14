# Effigy auf dem Legion 7

Mit [Codex, MCP und CLI](codex.md) kannst du ganze Aufträge vom Prompt bis zum Export starten und überwachen.

## Erster Start unter Windows

1. Entpacke die RGP-Windows-ZIP vollständig in einen neuen, kurzen, beschreibbaren Pfad, etwa `D:\RGP\Effigy`. Beende eine bereits laufende Effigy-Instanz.
2. Starte **run.bat**. Die Windows-ZIP enthält die fertige Oberfläche und uv. Beim ersten Start werden unter anderem Python, GPU-Pakete und Blender heruntergeladen. Für den Quellcode von GitHub gilt zusätzlich [SETUP.md](../../SETUP.md).
3. Wähle in **Setup** den Modellordner. Vorhandene Downloads kannst du über den bisherigen Modellordner weiterverwenden. Belasse ihn für einen vollständig getrennten Test auf der Voreinstellung.
4. Für Entwürfe und Texturen installiere **Fast**. Beantrage dafür Zugang zu [DINOv3 ViT-L](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m) und melde dich in Setup bei Hugging Face an. Für Figuren mit Rig und vorgefertigten Bewegungen wähle **Game characters**.

Die Modellberechnung läuft lokal. Die ZIP enthält keine KI-Gewichte. Downloads und die Freigabe der jeweiligen Modellbedingungen erfolgen beim Einrichten.

## Sound aus Text und eigener Aufnahme

1. Melde dich in Setup bei Hugging Face an, bestätige die Bedingungen für [Stable Audio 3 Small-SFX](https://huggingface.co/stabilityai/stable-audio-3-small-sfx) und installiere die gleichnamige Option. Effigy lädt rund 3,49 GB Modellgewichte. Plane unter Windows zusätzlich etwa 6 GB im Programmordner für die Audio-Umgebung und Platz für temporäre Downloads ein. Bei einem Wechsel des Programmordners mit vorhandenem Modellordner hilft **Repair**.
2. Öffne das animierte Modell. Wähle unter **Export** Godot, Unity, Unreal oder Web und aktiviere **Generate a sound effect**. Ein statisches 3D-Modell kann ebenfalls einen einzelnen Sound bekommen.
3. Beschreibe den gewünschten Klang in **Sound prompt**. Ohne Aufnahme reicht der Text. Für eine Vorlage nimm am Mikrofon ein Geräusch auf oder wähle eine Audiodatei. Effigy verwendet bis zu zehn Sekunden ab Anfang. Stelle die gewünschte Ausgabelänge auf 0,5 bis 10 Sekunden. Längere Aufnahmen werden darauf gekürzt, kürzere mit Stille aufgefüllt.
4. **Reference strength** bestimmt, wie viel vom Ausgangsklang erhalten bleibt. Versuche zunächst 35–50 %. Eine höhere Einstellung kann die Stimme hörbar lassen. Das Modell verarbeitet die Aufnahme als Klang. Worte darin werden nicht automatisch zum Textprompt. Für eine Wiederholung die Referenz erneut hinzufügen. Effigy löscht die temporäre Kopie nach dem Auftrag. Die generierte WAV-Datei und der Textprompt bleiben im Projekt.
5. Unter **Sound timing** setzt **Once per animation clip** den Beginn des Effekts in Sekunden ab Clipstart. **At each foot contact** setzt denselben generierten Einzelschritt an alle erkannten Kontakte. Bei mehreren Animationen gilt die Auswahl für alle Clips im Export. Für unterschiedliche Klänge pro Bewegung die Clips getrennt exportieren.

| Beispiel | Aufnahme | Sound prompt | Timing |
| --- | --- | --- | --- |
| Magischer Impuls | Kurzes ansteigendes „Wuuusch“ | A short magical air whoosh rising into a soft glass chime, dry, no voices | Einmal bei 0,35 s oder am passenden Animationsbild |
| Stiefel auf Kies | Ein einzelnes dumpfes „Tschk“ | One heavy leather boot landing on wet gravel, close, one impact, no ambience | Bei jedem Fußkontakt, 0,6 s |
| Kreatur | Ein kurzes Brummen | Small forest creature, one low curious chirp, close and dry, no music | Einmal am Beginn der Kopfbewegung |

**Ergebnis.** Spiele im Export die Vorschau ab. Verwende in der Engine entweder die Einzeldatei `sound.wav` mit den Ereignissen aus `sound.json` oder starte die passende `sound_clip_001.wav` zeitgleich mit der Animation. Die Nummer folgt der Clipreihenfolge im JSON. Bei Geschwindigkeitswechseln oder Übergängen eignen sich die Einzelereignisse besser. Die importierte GLB- oder FBX-Datei startet die Wiedergabe nicht von selbst. Die WAVs sind Mono, 48 kHz, 16 Bit. Ein Effekt am Ende eines Clips wird im Mix abgeschnitten. Die Einzeldatei bleibt vollständig. Für Clips über 60 Sekunden oder jenseits von insgesamt fünf Minuten Vorschau gibt es nur Ereignisse und Einzeldateien.

**Ohne Audio-Modell.** Unter **Footstep sounds** stehen Stein, Holz und Gras zur Verfügung. Effigy berechnet je vier Varianten mit klassischer Klangsynthese und schreibt `footsteps.json`. Die Erkennung tastet die Höhe beider Füße mit 60 Hz ab. Sie setzt benannte Fußgelenke, Metermaß und ebenen Boden voraus. Stehen erzeugt keine erfundenen Schritte. Prüfe Treppen, Sprünge und unübliche Skelette im Spiel. Fehlende Kontakte verhindern den Export des Einzelklangs nicht.

Die Berechnung bleibt nach der Installation lokal. Für Mikrofonzugriff den lokalen Effigy-Browser auf demselben Gerät öffnen und den Mikrofonzugriff zulassen. Die Dateiauswahl funktioniert auch ohne Mikrofon. Bei kommerzieller Nutzung die [Stability-Lizenz und Registrierung](https://stability.ai/license) sowie die Bedingungen auf der Modellseite prüfen.

## Krea 2 Turbo auf der RTX 3080 Laptop

Installiere **Krea 2 Turbo · Q6_K** einzeln unter **Setup**, am besten vor der geführten 3D-Einrichtung. Lies die [Krea 2 Community License](https://www.krea.ai/krea-2-licensing) und bestätige sie bei Zustimmung. Die kostenlose kommerzielle Nutzung setzt unter anderem weniger als eine Million US-Dollar Gesamtumsatz einschließlich verbundener Unternehmen in den zurückliegenden zwölf Monaten voraus. Prüfe Eingaben und Ergebnisse vor der Nutzung.

Plane etwa 18 GB freien Platz ein. Der [Q6_K-Transformer](https://huggingface.co/realrebelai/KREA-2_GGUFs) allein belegt rund 10,52 GB. Textencoder, VAE, Laufzeit und Freistellung kommen dazu. Sobald alle Dateien bereitstehen, bevorzugt die Oberfläche Krea für neue 3D-Referenzen. Effigy erstellt vier Vorschläge nacheinander. Z-Image bleibt für die Bildauswahl verfügbar, wenn installiert, und übernimmt weiterhin 2D-Werkzeuge.

- Starte mit der Voreinstellung für die 32 GB Arbeitsspeicher. Effigy nutzt die CPU und speicherabgebildete Gewichte. Z-Image und Krea belegen die GPU nicht gleichzeitig.
- Wenn der Arbeitsspeicher knapp wird, wähle **Stream Krea weights from SSD**. Der Modellordner sollte auf der internen SSD liegen. [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp/blob/master/docs/guides/backend.md) lädt dabei Gewichte bei Bedarf nach. Das spart RAM und kann länger dauern. Die Speichervorgaben der Laufzeit sind Planungswerte für die Modellverwaltung. CUDA, Windows und Zwischenergebnisse benötigen zusätzlichen Platz.
- Für den Vergleich öffne bei laufendem Effigy PowerShell im Installationsordner und starte `.\benchmark-legion.bat images`. Der Test behält das Asset **gpu report** in der History. Er erzeugt mit dem gleichen Prompt und Seed 7 je ein Bild in beiden Krea-Modi und optional mit installiertem Z-Image. Vergleiche Bildqualität, `seconds` und `gpu_peak_gb`. Der PyTorch-Wert allein erfasst die externe Krea-Laufzeit nicht.

## Welche Einstellung passt?

Bei einer RTX 3080 Laptop mit 16 GB VRAM und 32 GB RAM empfiehlt Effigy automatisch **Fast**. Eine bereits gespeicherte Auswahl hat Vorrang. Im Bereich **Generate 3D** kannst du jederzeit wechseln.

| Ziel | Profil | Einstellungen |
| --- | --- | --- |
| Silhouette und Proportionen prüfen | Draft | 512, 8 Schritte, 1K-Textur, Ziel 50.000 Dreiecke |
| Ausgewählten Entwurf neu berechnen | Fast | 1024-Kaskade, 12 Schritte, 2K-Textur |
| Eine alternative Grundform testen | VecShape INT8 | 30 Schritte, zunächst ohne Textur |
| Form vor der Spielaufbereitung verfeinern | Direct3D V3 1.1 Balanced | 1024, 8 Schritte je Stufe |

Nutze für mehrere Entwürfe nacheinander dasselbe Profil. So kann der TRELLIS-Worker geladen bleiben. Beim Wechsel zwischen Draft, Fast und Texturierung gibt Effigy den alten Prozess frei. Draft überspringt zwei 1024er-Gewichtsdateien beim Laden. Der Fast-Download enthält sie weiterhin. Ein Wechsel von Draft zu Fast erzeugt eine neue Variante aus dem Referenzbild. Auch bei gleichem Seed kann sich die Form ändern.

## Direct3D 1.1 und optionale Geometrie-Werkzeuge

Starte einmal **install-direct3d.bat** im Effigy-Ordner, wenn du beide Werkzeuge nutzen möchtest. Sie teilen sich eine eigene Python-3.13-Umgebung. ComfyUI und ein separater Node-Editor entfallen. Für Direct3D V3 braucht dein Konto Zugriff auf [DINOv3 ViT-H+](https://huggingface.co/facebook/dinov3-vith16plus-pretrain-lvd1689m). Bei ausstehender Freigabe kannst du VecShape bereits verwenden. Nach der Freigabe den Installer erneut starten und Effigy neu öffnen.

Alternativ kannst du im Effigy-Ordner in PowerShell nur den gewünschten Teil installieren.

| Auswahl | Befehl |
| --- | --- |
| Nur VecShape mit DINOv2 | `./install-direct3d.bat --only vecshape` |
| Nur Direct3D bis 1024, z. B. für ein frisches Fast-Modell | `./install-direct3d.bat --only direct3d` |
| Beide Werkzeuge mit Direct3D bis 512 | `./install-direct3d.bat --resolution 512` |

Der Installer prüft die Quelldateien und Modellgewichte beim Herunterladen. Die zusätzliche Stufe 1536 ist experimentell und wird nur mit `--resolution 1536` geladen. Der verfügbare Speicher wird vor jedem Lauf geprüft. Die Budgets der optionalen Modelle sind Schätzwerte. Bei Speicherknappheit zuerst **Preview** mit 512 und nur der Vorderansicht verwenden.

1. Bild hochladen und Hintergrund entfernen. Für mehrere Ansichten zuerst das Ansichtsblatt aufbereiten, mit der Vorderansicht an erster Stelle.
2. Unter **Generate 3D → VecShape INT8 · optional geometry** die gewünschte Direct3D-Stufe oder **Off** wählen. Mit **Generate and refine** speichert Effigy zwei getrennte Versionen. Alternativ bei einem frisch erzeugten TRELLIS- oder Pixal3D-Modell **Refine geometry with Direct3D V3 1.1** wählen. Die Verfeinerung gehört vor die UVs und das Rigging.
3. Mit **Prepare model** die Geometrie für das Spiel vereinfachen und UVs erstellen. Für VecShape bei installiertem Fast **Generate PBR textures with TRELLIS.2** aktivieren. Bei TRELLIS-Ausgaben kann Bake das ursprüngliche Farbvolumen nutzen. Nach starken Formänderungen die Textur an dünnen Stellen kontrollieren.
4. Bei einer Figur anschließend im Bereich **Character** Skelett, Hautgewichte und Bewegungen prüfen. Vor dem Export auf Verformungen an Schultern, Knien und Fingern achten.

## Leistung auf deinem Gerät messen

Lass Effigy nach der Fast-Installation geöffnet und starte **benchmark-legion.bat** bei leerer Warteschlange. Verwende Netzbetrieb und schließe andere GPU-intensive Anwendungen. Der Test legt ein temporäres Asset mit dem mitgelieferten Fassbild an, verwendet Seed 7 und schreibt **gpu-report-…json** in den Effigy-Ordner. Der Doppelklick verschickt den Bericht nicht.

Vergleiche `seconds` und `gpu_peak_gb` bei gleichem Ausgangszustand. Ein erster Durchlauf kann Modellladezeiten enthalten. Draft und Fast liefern direkt Texturen. VecShape erzeugt die Form, der Direct3D-Test misst nur die anschließende Verfeinerung. Er verwendet bevorzugt das Fast-Ergebnis und benötigt die 1024er-Stufe. Ohne Fast kann er ein im selben Test entstandenes VecShape- oder Draft-Ergebnis verwenden. Fehlende Modelle erscheinen als `skipped`.

Die Windows-CUDA-Ausführung mit vollständigen Gewichten und die tatsächliche Laufzeit auf diesem Laptop sind noch zu erproben.


## Aktualisierung vom 14. Dezember 2026

**Direct3D 1.1 INT8** verwendet die neu trainierten Geometriestufen in einem eigenen Modellordner. Wiederhole nach dem Update `install-direct3d.bat --only direct3d`. Alte Gewichte bleiben erhalten. Die Stufen 512 und 1024 belegen zusammen rund 3,43 GB. Der bereits vorhandene DINOv3 ViT-H+ kann weiterverwendet werden. Auch der Modellcode wird auf einen geprüften Stand aktualisiert. Die Windows-Laufzeit verwendet BF16 für die Berechnung und INT8 für die quantisierten Gewichte.

**Surface normals for Direct3D** ist eine optionale Setup-Gruppe mit rund 2,58 GB Download. Sie nutzt Marigold Normals 1.1 mit vier Schritten und einer Arbeitsauflösung bis 768 Pixel. Die Ausgabe behält Größe und Transparenz der Originalvorlage. Wähle bei der Verfeinerung **Predicted surface normals**. Diese Variante unterstützt zunächst eine Vorderansicht. Mehransicht verwendet weiterhin die ursprünglichen Farbreferenzen. Vorlagen mit wenig Forminformation können trotz dieser Hilfe zusätzliche Kontrolle benötigen.

**Details für das Spiel** werden aus der verfeinerten Oberfläche auf das vereinfachte Modell gebacken. Die Farbinformationen bleiben an das ursprüngliche TRELLIS-/Pixal3D-Ergebnis gebunden. Die verfeinerten Rezepte verwenden `hi_denoise: 2` für eine leichte Glättung der hochauflösenden Normalen. Bei `conditioning: "image"` kannst du die neue Geometrie auch direkt aus der ursprünglichen Farbvorlage erzeugen.

**Krea 2 Turbo W4A4** ist ein zusätzlicher, optionaler Nunchaku-Modus für Windows mit NVIDIA-GPU. Der ursprüngliche Q6-Modus bleibt verfügbar und voreingestellt. Der zusätzliche Download umfasst ungefähr 17,37 GB Modelle sowie eine eigene Python-Umgebung. Der Textencoder, der quantisierte Transformer und der VAE-Decoder werden nacheinander geladen. W4A4 unterstützt das Q6-SSD-Streaming nicht. Seine Laufzeit und Bildqualität auf deinem Legion 7 sind noch zu vergleichen.

Für einen Vergleich von Direct3D mit Farb- und Normalenreferenz starte bei laufendem Effigy `benchmark-legion.bat quality`. Beide Verfeinerungen erhalten dasselbe Fast-Modell und denselben Seed. Die Bilder und Modelle bleiben im Asset **gpu report**, die Messdaten stehen in der erzeugten JSON-Datei. Der Modus `benchmark-legion.bat images` vergleicht die installierten Bildgeneratoren.

Der [Recherche- und Prüfbericht](../bench/rgp-2026-12-14.md) trennt integrierte Funktionen, externe Messungen und noch ungeprüfte Hardwareausführung.

## Technikcheck vom 12. Dezember 2026

**Was passt auf 16 GB VRAM?** Die Dateigröße eines Gewichts ist kein Spitzenwert für den Grafikspeicher. [Strata](https://www.stratat.com/de/releases/v0.2.20) verteilt für bestimmte Sprachmodelle die jeweils aktiven Experten auf GPU, CPU, RAM und SSD. Ein dichtes Diffusionsmodell benötigt bei jedem Entrauschungsschritt erneut viele Gewichte. Deshalb priorisiert Effigy das Auslagern ganzer Stufen. TRELLIS.2 und Pixal3D laden bereits stufenweise auf die GPU. Der neue SSD-Schalter betrifft Krea. Wenn große Zwischenwerte beim Decodieren den Speicher füllen, helfen je nach Modell [Kacheln und kleinere Batches](https://huggingface.co/docs/diffusers/optimization/memory) oder bei der Geometrie eine kleinere Auflösung. Beginne für 3D mit Draft 512.

**Was bringt SVDQuant?** Für Krea 2 Turbo existiert eine [W4A4-Version mit Nunchaku](https://huggingface.co/felipesztutman/Krea-2-Turbo-W4A4-Nunchaku). Ihr [Transformer](https://huggingface.co/felipesztutman/Krea-2-Turbo-W4A4-Nunchaku/tree/main) belegt 7,97 GB. Der Anbieter hat die Laufzeit unter Windows 11 auf einer RTX 3090 mit derselben Ampere-Rechnergeneration erprobt. Ein Messwert für die 3080 Laptop fehlt. Der Pfad benötigt passende Gewichte und [spezielle Rechenkerne](https://github.com/sztlink/krea2-nunchaku). Q6_K bleibt die Voreinstellung. W4A4 ist jetzt eine zusätzliche Setup-Option für einen Vergleich auf dem Legion 7.

**Welcher Teil der 3D-Pipeline dauert am längsten?** Das Paper [Sprint3D](https://arxiv.org/abs/2611.16701) fand in der öffentlichen Pixal3D-Pipeline auf einer H200 rund 85 % der Laufzeit in der Mesh-Nachbearbeitung, insbesondere den UVs. Effigy hat einen eigenen Exportpfad. Der lokale GPU-Bericht trennt deshalb Volumendaten, Mesh und UVs, Texturberechnung und Speichern sowie Vorschau. Bei hohem Anteil von `seconds_mesh_uv` zuerst die Dreieckszahl testen. Bei hohem `seconds_sample` Auflösung und Abtastschritte vergleichen.

### YouTube vom 6. bis 12. Dezember 2026

Geprüft wurden Veröffentlichungsdatum, Beschreibung und Kapitel. Die Links öffnen die passenden Stellen. Laufzeiten auf anderen GPUs sind keine Messwerte für das Legion 7.

| Datum | Video und Kapitel | Relevanz für Effigy |
| --- | --- | --- |
| 7.12. | [Stefan 3D AI ab 16:49](https://www.youtube.com/watch?v=WcJBCMwj6yk&t=1009s), [ab 22:49](https://www.youtube.com/watch?v=WcJBCMwj6yk&t=1369s) | Retopologie, UVs und Baking vor dem Rigging prüfen. Die gezeigten Dienste sind kein Beleg für eine vollständig lokale Pipeline. |
| 8.12. | [SECourses ab 40:23](https://www.youtube.com/watch?v=Bnt4TsosWaA&t=2423s) | Geräusche aus Text und aus Videobildern. Für vorhandene 3D-Daten kann Effigy Fußkontakte direkt aus den Gelenken lesen. Damit entfällt der Umweg über ein gerendertes Video. |
| 9.12. | [AI Signal Check ab 0:12](https://www.youtube.com/watch?v=LrNqwT4UZ8w&t=12s) | [ComfyUI 0.48](https://github.com/Comfy-Org/ComfyUI/releases/tag/v0.48.0) unterstützt Direct3D-V3 und Spark Attention. Ob beides gemeinsam im konkreten Modell schneller läuft, erfordert einen Vergleich. Effigy bleibt ohne separate ComfyUI-Oberfläche nutzbar. |

Für Geräusche aus einer eingesprochenen Klangskizze gibt es auch [VTS](https://github.com/thxxx/VTS). Dieser Build nutzt die [Audio-to-Audio-Funktion von Stable Audio 3](https://github.com/Stability-AI/stable-audio-3/blob/main/docs/workflows/inference.md#audio-to-audio). So deckt ein einzelnes Zusatzmodell Text und Aufnahme ab.

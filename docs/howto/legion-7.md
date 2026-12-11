# Effigy auf dem Legion 7

## Erster Start unter Windows

1. Entpacke die RGP-Windows-ZIP vollständig in einen neuen, kurzen, beschreibbaren Pfad, etwa `D:\RGP\Effigy`. Beende eine bereits laufende Effigy-Instanz.
2. Starte **run.bat**. Die Windows-ZIP enthält die fertige Oberfläche und uv. Beim ersten Start werden unter anderem Python, GPU-Pakete und Blender heruntergeladen. Für den Quellcode von GitHub gilt zusätzlich [SETUP.md](../../SETUP.md).
3. Wähle in **Setup** den Modellordner. Vorhandene Downloads kannst du über den bisherigen Modellordner weiterverwenden. Belasse ihn für einen vollständig getrennten Test auf der Voreinstellung.
4. Für Entwürfe und Texturen installiere **Fast**. Beantrage dafür Zugang zu [DINOv3 ViT-L](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m) und melde dich in Setup bei Hugging Face an. Für Figuren mit Rig und vorgefertigten Bewegungen wähle **Game characters**.

Die Modellberechnung läuft lokal. Die ZIP enthält keine KI-Gewichte. Downloads und die Freigabe der jeweiligen Modellbedingungen erfolgen beim Einrichten.

## Welche Einstellung passt?

Bei einer RTX 3080 Laptop mit 16 GB VRAM und 32 GB RAM empfiehlt Effigy automatisch **Fast**. Eine bereits gespeicherte Auswahl hat Vorrang. Im Bereich **Generate 3D** kannst du jederzeit wechseln.

| Ziel | Profil | Einstellungen |
| --- | --- | --- |
| Silhouette und Proportionen prüfen | Draft | 512, 8 Schritte, 1K-Textur, Ziel 50.000 Dreiecke |
| Ausgewählten Entwurf neu berechnen | Fast | 1024-Kaskade, 12 Schritte, 2K-Textur |
| Eine alternative Grundform testen | VecShape INT8 | 30 Schritte, zunächst ohne Textur |
| Form vor der Spielaufbereitung verfeinern | Direct3D V3 Balanced | 1024, 8 Schritte je Stufe |

Nutze für mehrere Entwürfe nacheinander dasselbe Profil. So kann der TRELLIS-Worker geladen bleiben. Beim Wechsel zwischen Draft, Fast und Texturierung gibt Effigy den alten Prozess frei. Draft überspringt zwei 1024er-Gewichtsdateien beim Laden. Der Fast-Download enthält sie weiterhin. Ein Wechsel von Draft zu Fast erzeugt eine neue Variante aus dem Referenzbild. Auch bei gleichem Seed kann sich die Form ändern.

## Optionale Geometrie-Werkzeuge

Starte einmal **install-direct3d.bat** im Effigy-Ordner, wenn du beide Werkzeuge nutzen möchtest. Sie teilen sich eine eigene Python-3.13-Umgebung. ComfyUI und ein separater Node-Editor entfallen. Für Direct3D V3 braucht dein Konto Zugriff auf [DINOv3 ViT-H+](https://huggingface.co/facebook/dinov3-vith16plus-pretrain-lvd1689m). Bei ausstehender Freigabe kannst du VecShape bereits verwenden. Nach der Freigabe den Installer erneut starten und Effigy neu öffnen.

Alternativ kannst du im Effigy-Ordner in PowerShell nur den gewünschten Teil installieren.

| Auswahl | Befehl |
| --- | --- |
| Nur VecShape mit DINOv2 | `./install-direct3d.bat --only vecshape` |
| Nur Direct3D bis 1024, z. B. für ein frisches Fast-Modell | `./install-direct3d.bat --only direct3d` |
| Beide Werkzeuge mit Direct3D bis 512 | `./install-direct3d.bat --resolution 512` |

Der Installer prüft die Quelldateien und Modellgewichte beim Herunterladen. Die zusätzliche Stufe 1536 ist experimentell und wird nur mit `--resolution 1536` geladen. Der verfügbare Speicher wird vor jedem Lauf geprüft. Die Budgets der optionalen Modelle sind Schätzwerte. Bei Speicherknappheit zuerst **Preview** mit 512 und nur der Vorderansicht verwenden.

1. Bild hochladen und Hintergrund entfernen. Für mehrere Ansichten zuerst das Ansichtsblatt aufbereiten, mit der Vorderansicht an erster Stelle.
2. Unter **Generate 3D → VecShape INT8 · optional geometry** die gewünschte Direct3D-Stufe oder **Off** wählen. Mit **Generate and refine** speichert Effigy zwei getrennte Versionen. Alternativ bei einem frisch erzeugten TRELLIS- oder Pixal3D-Modell **Refine geometry with Direct3D V3** wählen. Die Verfeinerung gehört vor die UVs und das Rigging.
3. Mit **Prepare model** die Geometrie für das Spiel vereinfachen und UVs erstellen. Für VecShape bei installiertem Fast **Generate PBR textures with TRELLIS.2** aktivieren. Bei TRELLIS-Ausgaben kann Bake das ursprüngliche Farbvolumen nutzen. Nach starken Formänderungen die Textur an dünnen Stellen kontrollieren.
4. Bei einer Figur anschließend im Bereich **Character** Skelett, Hautgewichte und Bewegungen prüfen. Vor dem Export auf Verformungen an Schultern, Knien und Fingern achten.

## Leistung auf deinem Gerät messen

Lass Effigy nach der Fast-Installation geöffnet und starte **benchmark-legion.bat** bei leerer Warteschlange. Verwende Netzbetrieb und schließe andere GPU-intensive Anwendungen. Der Test legt ein temporäres Asset mit dem mitgelieferten Fassbild an, verwendet Seed 7 und schreibt **gpu-report-…json** in den Effigy-Ordner. Der Doppelklick verschickt den Bericht nicht.

Vergleiche `seconds` und `gpu_peak_gb` bei gleichem Ausgangszustand. Ein erster Durchlauf kann Modellladezeiten enthalten. Draft und Fast liefern direkt Texturen. VecShape erzeugt die Form, der Direct3D-Test misst nur die anschließende Verfeinerung. Er setzt ein erfolgreiches VecShape-Ergebnis und die 1024er-Stufe voraus. Fehlende Modelle erscheinen als `skipped`.

Die Windows-CUDA-Ausführung mit vollständigen Gewichten und die tatsächliche Laufzeit auf diesem Laptop sind noch zu erproben.

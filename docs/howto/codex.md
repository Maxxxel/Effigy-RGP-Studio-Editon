# Effigy aus Codex und PowerShell steuern

## Einmal in Windows einrichten

1. Entpacke die Windows-ZIP an ihrem endgültigen Ort und starte `run.bat`. Lass das Fenster während der Arbeit geöffnet. Für die CLI genügt der laufende Effigy-Server.
2. Richte unter **Setup** die benötigten Modelle ein. Die Beispielfigur verwendet Krea 2 Turbo, Fast, die A-Pose und Game characters. Hinweise zu Downloads, Lizenzen und Speicher findest du im [Legion-Leitfaden](legion-7.md).
3. Für lokales Codex mit installierter Codex-CLI starte einmal `connect-codex.bat` im Effigy-Ordner. Das Skript registriert den MCP-Server `effigy` für dein Benutzerkonto. Es lässt abweichende Einträge unverändert. Prüfe den Pfad bei Bedarf mit `codex mcp get effigy`. Ohne Codex-CLI kannst du die Codex-Konfiguration aus Effigy Setup in `~/.codex/config.toml` übernehmen.
4. Öffne eine neue lokale Codex-Sitzung. Als erster Test eignet sich dieser Auftrag.

> Nutze Effigy. Prüfe mit studio_status, welche Modelle installiert sind. Plane mit run_pipeline und dry_run=true einen humanoiden Waldläufer mit Krea, Fast, Idle_A, Walk und Schritten auf Gras für Godot. Zeige mir die fehlenden Modelle und den Ablauf.

Nach der Einrichtung kannst du beispielsweise folgenden Auftrag geben.

> Erzeuge den Waldläufer aus dem Plan. Verfolge die Pipeline bis zum Ende, prüfe das Rig und die Validierung und kopiere den fertigen Export samt Sounds nach D:\Spiel\Assets. Nenne mir den Zielordner und alle Warnungen.

Der Zielordner muss existieren. Die Generierung läuft auf dem Effigy-Rechner. Für die CLI brauchst du kein Codex-Konto. Für die Codex-Nutzung gelten die Bedingungen deines Zugangs. Die lokale Registrierung verbindet keinen entfernten Cloud-Computer mit deinem Laptop.

## Direkt in PowerShell

Im entpackten Effigy-Ordner zeigen diese Befehle die verfügbaren Werkzeuge und planen eine Figur ohne GPU-Auftrag.

```powershell
.\effigy.bat list
.\effigy.bat studio_status
.\effigy.bat describe_pipeline
.\effigy.bat list_clips
.\effigy.bat schema run_pipeline
.\effigy.bat run_pipeline "@mcp/examples/scout-plan.json"
```

Der folgende Befehl startet die Generierung. Passe bei Bedarf vorher die [Beispieldatei](../../mcp/examples/scout.json) an.

```powershell
.\effigy.bat run_pipeline "@mcp/examples/scout.json" --wait 1800
```

Ohne `--wait` erhältst du sofort die `pipeline_id`. Bei einem Timeout oder einer getrennten Sitzung läuft der Auftrag in Effigy weiter. Mit `.\effigy.bat list_pipelines` findest du die letzten Aufträge. Für eine bestimmte ID kannst du so weiterwarten.

```powershell
@{pipeline_id="ID_HIER_EINSETZEN"} | ConvertTo-Json -Compress | .\effigy.bat pipeline_status - --wait 300
```

`cancel_pipeline` mit derselben ID bricht die Kette ab. Nach einem Neustart von Effigy bleiben abgeschlossene Versionen erhalten. Die laufende Kette und ihr Status werden dabei nicht wiederhergestellt. Die CLI liefert JSON. Der Exitcode ist 0 bei Erfolg, 1 bei einem Fehler, 2 bei ungültiger Bedienung und 3 beim Zeitlimit.

## Welches Rezept passt?

| Rezept | Eingabe | Ergebnis |
| --- | --- | --- |
| `game-character` | Text oder Bild eines Humanoiden | 3D-Modell mit UVs, Texturen, Rig, Animation, Prüfung und Export |
| `game-prop` | Text oder Bild eines Gegenstands | Texturiertes Spielobjekt mit Prüfung und Export |
| `animated-export` | Version mit Rig oder vorhandener Animation | Optional neue Bewegungen, Prüfung und Export |

Für ein neues Asset gib `name` an. Bei einem vorhandenen Asset verwende `asset_id` und für den Einstieg ab einer bestimmten Version deren ID als `parent`. Bei einem bereits freigestellten Bild entfällt der Prompt. Für ein unbearbeitetes Bild nutze `prepare: true`. Ein neuer Auftrag mit `name` erzeugt ein neues Asset.

- `generator` ist standardmäßig `krea`. Mit `disk: true` liest Krea Gewichte bei Bedarf von der SSD. Bei einer passenden A-Pose kannst du mit `canon: false` das erneute Zeichnen überspringen.
- Wähle `clips` aus `list_clips` oder beschreibe eine Bewegung mit `motion_prompt` und `motion_seconds` für Kimodo.
- Mit `refine` wählst du `off`, `preview`, `balanced` oder `detail` für Direct3D 1.1 zwischen 3D-Erzeugung und Spielaufbereitung. `conditioning: "normal"` berechnet zusätzlich aus dem Originalbild eine Normalenansicht. Dafür muss die optionale Gruppe **Surface normals for Direct3D** installiert sein. Ohne diese Auswahl bleibt das Farbbild die Referenz. Die Standardrezepte lassen die Verfeinerung ausgeschaltet.
- Mit `generator: "krea"` und `backend: "w4a4"` wählst du den optionalen Nunchaku-Modus. Installiere zuvor **Krea 2 Turbo · W4A4** und bestätige die Modellbedingungen. Der voreingestellte Modus heißt `q6`. Das SSD-Streaming über `disk` gehört zu Q6.
- Als `profile` stehen `godot`, `unity`, `unreal` und `web` zur Wahl. `footsteps` erzeugt für `stone`, `wood` oder `grass` prozedurale Schritte. Eine Animation mit erkennbaren Fußgelenken und Bodenkontakten liefert Zeitmarken.
- Prüfe nach `done` die Version des Schritts `check` mit `get_version`. Eine abgeschlossene Prüfung kann Warnungen oder Fehler im Modell melden. Für `copy_export` brauchst du `asset_id`, die Exportversion als `version` und einen vorhandenen absoluten Pfad als `to_folder`. Bestehende Ausgaben werden übersprungen.

## Klang mit Text oder eigener Aufnahme

Installiere für generierte Effekte Stable Audio 3 Small-SFX. Ersetze im Beispiel `footsteps` durch dieses Feld in `options`.

```json
"sfx": {"prompt": "Single soft leather boot step on damp grass, dry recording", "sync": "feet", "seconds": 0.6, "seed": 7}
```

Für eine eigene Vorlage wähle ein bestehendes Asset oder lege es mit `create_asset` an. Übergib `sound_reference` die `asset_id` und unter `path` den absoluten Pfad einer PCM-WAV-Datei von höchstens zehn Sekunden. Setze die zurückgegebene `id` in `sfx.reference` und z. B. `0.4` in `sfx.strength`. Starte die Pipeline für dieselbe `asset_id`. Die Referenz ist einmalig. Für einen einzelnen Effekt je Clip verwende `"sync": "once", "at": 0.35` für einen Beginn nach 0,35 Sekunden.

## Eigene Abläufe und Blender

Das [Detailbeispiel](../../mcp/examples/scout-detail.json) verwendet Krea Q6, Fast, Direct3D 1.1 Balanced und eine Marigold-Normalenansicht. Es enthält `dry_run: true`. Ändere dies nach dem Einrichten der benötigten Modelle zu `false`, um die Figur zu erzeugen.

`describe_steps` beschreibt Einzelschritte. Für eigene Ketten verwende `steps` mit bis zu 64 Einträgen. Jeder enthält `step` sowie optional `id`, `params` und `on`. Standardmäßig geht das letzte Ergebnis in den nächsten Schritt. Mit `on` wählst du `input` oder eine frühere Schritt-ID. In Parametern fügt `{"$version":"schritt_id"}` die entstandene Version ein.

Effigy startet Blender für die Standardabläufe im Hintergrund. Zum gezielten Nachbearbeiten kannst du mit eingerichteter Blender-Anbindung eine Version über `open_in_blender` öffnen und mit `pull_from_blender` als neue Version zurückholen. Ein zusätzlicher Blender-MCP-Server ist für die Rezepte entbehrlich.

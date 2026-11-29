# Kopiere jede Stimme mit 3-5 sekunden aufnahme

- Stimmen kann man jetzt mit lokaler KI leicht klauen
- 3-5 Sekunden reichen schon für erstaunlich gute Qualität
- Alles lokal, nur wenig compute nötig
- Viele Modelle nur wenige Gigabytes groß (<4)

# Weiterführende Links

- https://github.com/Neywa-Labs/mlx-audio
- https://lucumr.pocoo.org/2026/10/29/qwen3-custom-voices/

# Beispiele

## Stimmreferenz aufnehmen (macOS)

```sh
./record_voice.py martin
```

Benötigt `ffmpeg` und Mikrofonzugriff für das Terminal. Vor der Aufnahme fragt es nach der Sprache (Enter = `de`). Die Aufnahme vom Standardmikrofon läuft bis **Ctrl-C**. Danach schlägt MLX-Audio (Voxtral STT) ein Transkript vor: direkt im Prompt korrigieren oder mit Enter übernehmen. Falls STT nicht verfügbar ist, den Wortlaut selbst eingeben. Das Modell kann beim ersten Mal heruntergeladen werden. Das Skript speichert `var/martin/reference-001.wav` (Mono, 24 kHz, PCM), `reference-001.txt` (UTF-8) und `reference-001.json` (Sprache). Weitere Aufnahmen erhalten fortlaufende Nummern; bei einem Aufnahmefehler oder leerem Transkript bleibt kein neues Referenzpaar zurück. Für das Klonen immer WAV und gleichnamige TXT zusammen verwenden, z. B. `--ref-audio var/martin/reference-001.wav --ref-text-file var/martin/reference-001.txt`. Das Verzeichnis `var/martin/` enthält alle Referenzpaare. `steer_loop.py`, `compare_models.py` und `q3_tts.py --clone` akzeptieren `--voice var/martin` statt einzelner Referenzdateien.

Bei `--voice var/martin` wählt die gemeinsame Auswahlfunktion das vollständige Referenzpaar mit der höchsten Nummer. Ein Paar besteht aus WAV, nicht leerer TXT und JSON mit einem Sprachcode. Unvollständige Paare werden übersprungen. Du musst keine Nummer angeben. Das Modell erhält nur das ausgewählte Paar, nicht alle Aufnahmen zusammen. `steer_loop.py` unterstützt derzeit `de` und `en`. `compare_models.py` verwendet die Sprache aus der JSON für die Ausgabe. `q3_tts.py --clone` verwendet WAV und TXT; sein Klonmodell erhält keinen separaten Sprachparameter.

```sh
./compare_models.py --model voxcpm2 --voice var/martin "Hallo!"
./q3_tts.py --clone --voice var/martin "Hallo!"
```

## Vergleich mit der mlx-audio-CLI

```sh
./compare_models_cli.sh martin.wav martin.txt \
  "Hallo Datengarten, dieser Satz wurde mit meiner geklonten Stimme erzeugt."
```

Erzeugt zehn neutrale Klone und zwei separat gekennzeichnete Steering-Proben. Jede erzeugte WAV wird sofort mit `afplay` abgespielt. Der Standardordner `comparisons/cli-<Hash>/` hängt vom Inhalt des Shell-Skripts, der Referenz-WAV, der Transkriptdatei und dem Sprechtext ab. Bei unveränderten Eingaben spielt ein erneuter Aufruf vorhandene WAVs nur ab, ohne Modelle zu laden. Alternativ: `./compare_models_cli.sh --play AUSGABEORDNER`. Beim normalen Aufruf werden fehlende WAVs im bestehenden Ordner nachgeneriert; `--play` überspringt sie ohne Generierung. Für eine vollständige Neugenerierung einen neuen Ausgabeordner als viertes Argument angeben. Eine geänderte Version von `mlx-audio` oder der Modelldateien wird nicht mitgehasht. `results.tsv` und die Logs zeigen fehlgeschlagene Generierungen. Das genaue Transkript der Referenzaufnahme muss in der Textdatei stehen. Beim ersten Lauf werden Modelle aus Hugging Face heruntergeladen; dafür ist eine Netzwerkverbindung nötig. Die Läufe laden jedes Modell einzeln; ihre Gesamtdauer ist kein fairer Geschwindigkeitsvergleich.


`./q3_tts.py --language german --instruct "Deep voice, first very laid back, then more and more excited"  "Ich bin da sehr unkreativ. Aber wenn wir daran arbeiten wird es bestimmt besser!"  --play`
`./q3_tts.py --language german --instruct "Mit tiefer sonorer stimme, anfangs ruhig, dann immer aufgeregter"  "Ich bin da sehr unkreativ. Aber wenn wir daran arbeiten wird es bestimmt besser!"  --play`



```sh
./compare_models.py \
  --model voxcpm2 \
  --ref-audio martin.wav \
  --ref-text-file martin.txt \
  --instruct "Speak calmly, warmly, with a natural conversational rhythm." \
  --output-dir comparisons \
  "Hallo, das ist ein Test meiner geklonten Stimme."
```


```sh
./compare_models.py \
  --all \
  --ref-audio martin.wav \
  --ref-text-file martin.txt \
  --output-dir comparisons \
  "Hallo, das ist ein Test meiner geklonten Stimme."
```

`--all` speichert jede WAV und spielt sie direkt danach mit `afplay` ab. Die Ergebnisse stehen im JSON-Manifest. `--play` bei einem einzelnen Modell spielt dagegen ohne dauerhafte WAV-Datei ab.

## Interaktiver Steering Loop

`./steer_loop.py --list-models` zeigt alle unterstützten Modellnamen und IDs. Ohne `--model` wählst du ein Modell mit `fzf`. Mit `--model voxcpm2` überspringst du die Auswahl. Ohne Sprechtext als Argument zeigt das Skript nach der Sprecher- und Modellauswahl `Text to speak: ` an. Bei Higgs steht dort ein bearbeitbarer Beispielsatz mit Inline-Tokens. Gepipter Text wird weiterhin bis EOF gelesen.

Ohne `--voice` oder `--ref-*` wählst du mit `fzf` einen Sprecher aus `var/`. Das Menü zeigt nur Verzeichnisse mit vollständigen Referenzpaaren. Mit `--voice var/martin` überspringst du die Sprecherauswahl. Das Modell wird beim Start einmal geladen. Vor jeder Eingabe erscheint die passende Hilfe; jede Ausgabe wird mit `afplay` abgespielt. WAV-Dateien werden zusätzlich unter `comparisons/steer-loop` gespeichert (`--no-save` deaktiviert nur das Speichern).

Verfügbare Modelle: `voxcpm2`, `higgs-v3`, `fish-drama3`, `omnivoice`, `chatterbox`, `ming3-dense`, `reverb`, `zonos3-mini`, `moss-v1.5`. Die Steuerung ist modellabhängig: Freitext, Tags, Expressivität oder Tempo. `fish-drama3` braucht laut MLX-Doku rund 26 GB Peak-RAM mit dem 4-Bit-Checkpoint. Nicht dabei: Qwen3 Base (Klonen ohne öffentliches Steering für dieselbe Stimme), Qwen3 CustomVoice (Steering nur mit Preset-Stimmen) und Ming-3.0 Tiny (deutsches Klonen und Controls sind getrennte Tasks). Die übrigen TTS-Familien wurden nicht pauschal aus „multilingual“ übernommen; entscheidend ist dokumentiertes Deutsch mit gleichzeitigem Klonen und Steering. Die Modellqualität und die Wirkung von Tags auf Deutsch müssen praktisch geprüft werden.

```sh
./steer_loop.py "Hallo, das ist ein Test meiner geklonten Stimme."
```

Mit `--voice PFAD` gibst du das Sprecherverzeichnis direkt an. Für Referenzen außerhalb von `var/<person>/` gib `--ref-audio pfad/zur.wav` und `--ref-text-file pfad/zur.txt` (oder `--ref-text "Wortlaut"`) an. Diese Optionen haben keine Default-Pfade; ohne JSON gilt dabei `--language de` (für Englisch: `--language en`). Die `--ref-*`-Optionen lassen sich nicht mit `--voice` kombinieren. Mit `--voice var/martin --language en` kannst du die deutsche Referenz für englische Ausgabe testen. `--language` ändert nur die Ausgabesprache, nicht die JSON der Referenz. Ohne `--language` gilt die Sprache aus der JSON. VoxCPM2, Higgs v3 und Fish Drama 3 haben keinen Sprachparameter und nutzen Text und Referenz; die übrigen Modelle bekommen den Sprachcode als Modellparameter. Dann im Prompt z.B. eingeben:

```text
Speak slowly, warmly, with a deep relaxed voice.
Speak excitedly, faster, with more energy and a smile.
q
```

Für Fish Drama 3:

```sh
./steer_loop.py --model fish-drama3 "Hallo, das ist ein Test meiner geklonten Stimme."
```

Fish Drama 3 zeigt wie Higgs den vollständigen Text zum Bearbeiten an (`fish-drama3 text>`). Ohne Textargument erscheint ein Beispielsatz mit `[whispers]`. Setze Tags wie `[whispers]` oder `[laughs]` an die gewünschte Stelle im Text. Enter wiederholt den zuletzt verwendeten Text; Ctrl-C beendet den Loop.

Bei den übrigen Modellen außer Higgs steht ein Beispiel im `steering>`-Prompt. Enter übernimmt den Vorschlag, oder du bearbeitest ihn. Chatterbox schlägt `0.7` vor, Reverb und ZONOS3-Mini `0.85`, MOSS v1.5 `[pause 1.2s]`. Bei diesen Modellen wiederholt `.` die letzte Steuerung; Ctrl-C beendet den Loop.

Für Higgs:

```sh
./steer_loop.py --model higgs-v3
```

Verfügbare Higgs Control Tokens: <https://huggingface.co/bosonai/higgs-audio-v3-tts-4b#control-tokens>

Ohne Textargument erscheint dieser bearbeitbare Vorschlag. Bei jedem weiteren Versuch steht der zuletzt verwendete vollständige Text im Prompt. Setze Control Tokens an die gewünschte Stelle. Enter übernimmt den angezeigten Text erneut; Ctrl-C beendet den Loop.

```text
<|prosody:expressive_high|>Aussprache <|prosody:pause|> <|sfx:cough|>ahem, mit verschiedenen prosodien.
```

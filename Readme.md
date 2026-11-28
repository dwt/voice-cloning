# Beispiele

## Vergleich mit der mlx-audio-CLI

```sh
./compare_cli_models.sh martin.wav martin.txt \
  "Hallo Datengarten, dieser Satz wurde mit meiner geklonten Stimme erzeugt."
```

Erzeugt fünf neutrale Klone (Qwen3 Base, VoxCPM2, Higgs v3, Ming 3.0 Dense, Audio8) und zwei separat gekennzeichnete Steering-Proben. Jede erzeugte WAV wird sofort mit `afplay` abgespielt. Der Standardordner `comparisons/cli-<Hash>/` hängt vom Inhalt des Shell-Skripts, der Referenz-WAV, der Transkriptdatei und dem Sprechtext ab. Bei unveränderten Eingaben spielt ein erneuter Aufruf vorhandene WAVs nur ab, ohne Modelle zu laden. Alternativ: `./compare_cli_models.sh --play AUSGABEORDNER`. Beim normalen Aufruf werden fehlende WAVs im bestehenden Ordner nachgeneriert; `--play` überspringt sie ohne Generierung. Für eine vollständige Neugenerierung einen neuen Ausgabeordner als viertes Argument angeben. Eine geänderte Version von `mlx-audio` oder der Modelldateien wird nicht mitgehasht. `results.tsv` und die Logs zeigen fehlgeschlagene Generierungen. Das genaue Transkript der Referenzaufnahme muss in der Textdatei stehen. Beim ersten Lauf werden Modelle aus Hugging Face heruntergeladen; dafür ist eine Netzwerkverbindung nötig. Die Läufe laden jedes Modell einzeln; ihre Gesamtdauer ist kein fairer Geschwindigkeitsvergleich.


`./q3_tts.py --language german --instruct "Deep voice, first very laid back, then more and more excited"  "Ich bin da sehr unkreativ. Aber wenn wir daran arbeiten wird es bestimmt besser!"  --play`
`./q3_tts.py --language german --instruct "Mit tiefer sonorer stimme, anfangs ruhig, dann immer aufgeregter"  "Ich bin da sehr unkreativ. Aber wenn wir daran arbeiten wird es bestimmt besser!"  --play`



```sh
./compare_cloning_models.py \
  --model voxcpm2 \
  --ref-audio martin.wav \
  --ref-text-file martin.txt \
  --instruct "Speak calmly, warmly, with a natural conversational rhythm." \
  --output-dir comparisons \
  "Hallo, das ist ein Test meiner geklonten Stimme."
```


```sh
./compare_cloning_models.py \
  --all \
  --ref-audio martin.wav \
  --ref-text-file martin.txt \
  --output-dir comparisons \
  "Hallo, das ist ein Test meiner geklonten Stimme."
```

## Interaktiver Steering Loop

```sh
./steer_loop.py \
  --model voxcpm2 \
  --ref-audio martin.wav \
  --ref-text-file martin.txt \
  "Hallo, das ist ein Test meiner geklonten Stimme."
```

Dann im Prompt z.B. eingeben:

```text
Speak slowly, warmly, with a deep relaxed voice.
Speak excitedly, faster, with more energy and a smile.
q
```

Für Fish:

```sh
./steer_loop.py --model fish "Hallo, das ist ein Test meiner geklonten Stimme."
```

Dann z.B.:

```text
whisper
excited
low voice
q
```

Für Higgs:

```sh
./steer_loop.py --model higgs-v3 "Hallo, das ist ein Test meiner geklonten Stimme."
```

Verfügbare Higgs Control Tokens: <https://huggingface.co/bosonai/higgs-audio-v3-tts-4b#control-tokens>

Dann z.B.:

```text
<|emotion:amusement|><|prosody:expressive_high|>
q
```

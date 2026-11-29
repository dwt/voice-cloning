# Kopiere jede Stimme mit 3-5 sekunden aufnahme

- Stimmen kann man jetzt mit lokaler KI leicht klauen
- 3-5 Sekunden reichen schon für erstaunlich gute Qualität
- Alles lokal, nur wenig compute nötig
- Viele Modelle nur wenige Gigabytes groß (<4)

# Weiterführende Links

- https://github.com/Neywa-Labs/mlx-audio
- https://lucumr.pocoo.org/2026/10/29/qwen3-custom-voices/

# Beispiele

Abhängigkeiten sind alle in [shell.nix](shell.nix) definiert, kann man da auch nachschauen und selbst installieren.

Der Code setzt auf audio-mlx weil war einfacher auf MacOS - aber lässt sich sicher einfach auf anderen Plattformen nachbauen. Die Modelle kommen alle letztlich von Hugging-Face.

## Stimmreferenz aufnehmen

```sh
./record_voice.py martin
```

Fragt ein paar Metadaten ab und nimmt mit `ffmpeg`eine Stimme zum kopieren auf. Beenden der Aufnahme mit *ctrl-c*. Ergebnisse wewrden in `var/$NAME` abgelegt und können bei shell tools oft mit --voice ausgewählt werden. Einfach mit vorhandenen Aufnahmen nachbaubar. Mehrere Aufnahmen mit dem gleichen `$NAME` 

## Sprach-Generatoren vergleichen

Verschiedene varianten Modelle zu vergleichen:

```sh
./compare_models.py --model voxcpm2 --voice var/martin "Hallo!"
./compare_models.py \
  --model voxcpm2 \
  --ref-audio martin.wav \
  --ref-text-file martin.txt \
  --instruct "Speak calmly, warmly, with a natural conversational rhythm." \
  --output-dir comparisons \
  "Hallo, das ist ein Test meiner geklonten Stimme."
./q3_tts.py --clone --voice var/martin "Hallo!"
./compare_models_cli.sh martin.wav martin.txt \
  "Hallo Datengarten, dieser Satz wurde mit meiner geklonten Stimme erzeugt."
```

## Durch Voice Steering Audio verbessern

Manche Modelle ermöglichen mit Steering Geschwindigkeit, Pausen, Aussprache, Stimmung zu steuern.

`./steer_loop.py` fragt mit `fzf` die optionen ab, oder `--help` für mehr Kontrolle.

```sh
./steer_loop.py "Hallo, das ist ein Test meiner geklonten Stimme."
```

Das Interface versucht etwas informationen über das verwendete steering System zu geben. Einfach rumprobieren. Jede Generierungen kann auch bei gleichem prompt ganz anders klingen. Rumprobieren. Teils ist das [auch extra Dokumentiert](Higgs-Control-Tokens.md).

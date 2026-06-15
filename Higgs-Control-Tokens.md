# Higgs Audio v3 Control Tokens

Quelle: <https://huggingface.co/bosonai/higgs-audio-v3-tts-4b#control-tokens>

Higgs Audio v3 unterstützt Inline-Control-Tokens direkt im Text. Alle Tags verwenden diese Syntax:

```text
<|category:value|>
```

Sie können am Anfang des Textes oder mitten im Text eingefügt werden.

## Grundregeln

### Delivery-Tokens zuerst

Tokens, die den ganzen Satz / Turn formen, sollten am Anfang des Inputs stehen:

- Emotion: `<|emotion:...|>`
- Style: `<|style:...|>`
- Prosody für Speed, Pitch, Expressiveness:
  - `<|prosody:speed_...|>`
  - `<|prosody:pitch_...|>`
  - `<|prosody:expressive_...|>`

Beispiel:

```text
<|emotion:amusement|><|prosody:expressive_high|>Hallo, das ist ein Test meiner geklonten Stimme.
```

### Positionale Tokens inline platzieren

Tokens, die an einer bestimmten Stelle passieren sollen, gehören genau an diese Stelle:

- Pausen:
  - `<|prosody:pause|>`
  - `<|prosody:long_pause|>`
- Sound effects:
  - `<|sfx:...|>`

Beispiel:

```text
Hallo, das ist ein Test. <|prosody:pause|> Jetzt spreche ich weiter.
```

### Sound effects brauchen Onomatopoesie

Jedes `<|sfx:...|>` sollte direkt danach einen passenden geschriebenen Laut bekommen.

Gut:

```text
<|sfx:laughter|>Hehe, das war lustig.
```

Schlechter:

```text
<|sfx:laughter|> Das war lustig.
```

## Emotion Tokens

| Token | Beschreibung |
|---|---|
| `<|emotion:elation|>` | Freude / Hochgefühl |
| `<|emotion:amusement|>` | Amüsement / spielerisches Lachen |
| `<|emotion:enthusiasm|>` | Enthusiasmus / Aufregung |
| `<|emotion:determination|>` | Entschlossenheit / Festigkeit |
| `<|emotion:pride|>` | Stolz / Selbstvertrauen |
| `<|emotion:contentment|>` | Ruhige Zufriedenheit |
| `<|emotion:affection|>` | Wärme / Zuneigung |
| `<|emotion:relief|>` | Erleichterung |
| `<|emotion:contemplation|>` | Nachdenklich / reflektierend |
| `<|emotion:confusion|>` | Verwirrung |
| `<|emotion:surprise|>` | Überraschung |
| `<|emotion:awe|>` | Ehrfurcht / Staunen |
| `<|emotion:longing|>` | Sehnsucht |
| `<|emotion:arousal|>` | Erhöhtes Begehren / Erregung |
| `<|emotion:anger|>` | Ärger / Wut |
| `<|emotion:fear|>` | Angst |
| `<|emotion:disgust|>` | Ekel |
| `<|emotion:bitterness|>` | Bitterkeit |
| `<|emotion:sadness|>` | Traurigkeit |
| `<|emotion:shame|>` | Scham |
| `<|emotion:helplessness|>` | Hilflosigkeit |

## Style Tokens

| Token | Beschreibung |
|---|---|
| `<|style:singing|>` | Singen |
| `<|style:shouting|>` | Rufen / projizierte Stimme |
| `<|style:whispering|>` | Flüstern |

## Prosody Tokens

### Speed

| Token | Effekt |
|---|---|
| `<|prosody:speed_very_slow|>` | ca. 0.65× Geschwindigkeit |
| `<|prosody:speed_slow|>` | ca. 0.85× Geschwindigkeit |
| `<|prosody:speed_fast|>` | ca. 1.2× Geschwindigkeit |
| `<|prosody:speed_very_fast|>` | ca. 1.4× Geschwindigkeit |

### Pitch

| Token | Effekt |
|---|---|
| `<|prosody:pitch_low|>` | ca. −3 Halbtöne |
| `<|prosody:pitch_high|>` | ca. +2.5 Halbtöne |

### Pauses

| Token | Effekt |
|---|---|
| `<|prosody:pause|>` | ca. 400–700 ms Pause |
| `<|prosody:long_pause|>` | ca. 700–1500 ms Pause |

### Delivery

| Token | Effekt |
|---|---|
| `<|prosody:expressive_high|>` | Ausdrucksstärkere Delivery |
| `<|prosody:expressive_low|>` | Flachere / neutralere Delivery |

## Sound Effect Tokens

Wichtig: SFX-Tokens sollten mit passender Onomatopoesie kombiniert werden.

| Token | Beschreibung | Vorgeschlagene Onomatopoesie |
|---|---|---|
| `<|sfx:cough|>` | Husten | `Ahem` |
| `<|sfx:laughter|>` | Lachen | `Haha` / `Hehe` |
| `<|sfx:crying|>` | Weinen | `Boohoo` / `Sob` |
| `<|sfx:screaming|>` | Schreien | `Ahh` / `Aaah` |
| `<|sfx:burping|>` | Rülpsen | `Burp` |
| `<|sfx:humming|>` | Summen | `Hmm` / `Mmm` |
| `<|sfx:sigh|>` | Seufzen | `Uh` / `Ahh` |
| `<|sfx:sniff|>` | Schniefen | `Sff` |
| `<|sfx:sneeze|>` | Niesen | `Achoo` |

## Beispiele für `steer_loop.py`

Start:

```sh
./steer_loop.py --model higgs-v3 "Hallo, das ist ein Test meiner geklonten Stimme."
```

Dann am `steering>`-Prompt einzelne Varianten testen.

### Amüsiert und expressiv

```text
<|emotion:amusement|><|prosody:expressive_high|>
```

### Ruhig, zufrieden, langsam

```text
<|emotion:contentment|><|prosody:speed_slow|><|prosody:expressive_low|>
```

### Warm und freundlich

```text
<|emotion:affection|><|prosody:expressive_high|>
```

### Tiefere Stimme, langsam

```text
<|prosody:pitch_low|><|prosody:speed_slow|>
```

### Begeistert und schneller

```text
<|emotion:enthusiasm|><|prosody:speed_fast|><|prosody:expressive_high|>
```

### Nachdenklich mit Pause im Text

Für Pausen muss der Token in den Zieltext selbst. Beispiel mit `compare_cloning_models.py`:

```sh
./compare_cloning_models.py \
  --model higgs-v3 \
  --ref-audio martin.wav \
  --ref-text-file martin.txt \
  --output-dir comparisons \
  --instruct "<|emotion:contemplation|><|prosody:expressive_low|>" \
  "Hallo, das ist ein Test. <|prosody:pause|> Ich denke kurz darüber nach."
```

### Lachen im Text

```sh
./compare_cloning_models.py \
  --model higgs-v3 \
  --ref-audio martin.wav \
  --ref-text-file martin.txt \
  --output-dir comparisons \
  --instruct "<|emotion:amusement|><|prosody:expressive_high|>" \
  "Das war wirklich unerwartet. <|sfx:laughter|>Hehe, damit habe ich nicht gerechnet."
```

## Praktische Hinweise

- Für globale Stimmung: Tokens in `--instruct` / am Anfang verwenden.
- Für Pausen und SFX: Tokens direkt in den gesprochenen Text einfügen.
- Mehrere Tokens können gestapelt werden.
- Nicht zu viele Tokens gleichzeitig verwenden; lieber Varianten einzeln testen.
- Für deutsche Sprache funktionieren die Tokens grundsätzlich, aber englische Onomatopoesie (`Hehe`, `Ahem`, `Achoo`) ist laut Model Card empfohlen.

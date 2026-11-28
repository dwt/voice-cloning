# Spec 2: Ein-Modell-Steering-Workflow mit LLM-Unterstützung

## Status

Grobentwurf / noch nicht interviewt.

Diese Spec ist ein Platzhalter, um später auf der abgeschlossenen ersten Szenario-Spec aufzusetzen.

## Bezug

Baut auf `audio/plans/mfa-helpdesk-voice-cloning-spec.md` auf.

Spec 1 definiert:

- Szenario: Helpdesk-/Mail-Account-Übernahme über Passwort-Reset
- Angriffskette: Slack-Text vorbereitend, Telefon-Snippet mit geklonter Stimme eskalierend
- Baseline-Texte
- vier initiale Steering-Varianten
- qualitative Bewertungskriterien

## Ziel von Spec 2

Einen effizienten, reproduzierbaren Workflow definieren, um mit **einem ausgewählten Voice-/TTS-Modell** verschiedene Steering-Ansätze für das bestätigte Telefon-Snippet auszuprobieren.

Der Workflow soll helfen zu verstehen:

- wie stark sich ein einzelnes Modell steuern lässt
- welche Prompt-/Inline-Tag-/Onomatopoeia-Ansätze funktionieren
- welche Varianten für das Helpdesk-Szenario plausibel wirken
- wie Ergebnisse und Parameter nachvollziehbar abgelegt werden
- ob die spätere Generalisierung auf mehrere Modelle sinnvoll ist

## Vorläufiger Scope

In Scope:

- genau ein Voice-/TTS-Modell
- bestätigter Telefon-Baseline-Text aus Spec 1
- vier bestätigte Steering-Varianten:
  1. neutral-sachlich
  2. gestresst, aber kontrolliert
  3. freundlich-vertraulich
  4. leicht genervt / unter Zeitdruck
- LLM-Unterstützung zur Generierung von Modell-spezifischen Steering-Vorschlägen
- reproduzierbare Ablage von Inputs, Parametern, Prompts, Audio-Outputs und Bewertung

Nicht in Scope:

- Vergleich mehrerer Modelle
- vollautomatisches Ranking
- echte Helpdesk-Interaktion
- operative Slack-Impersonation
- finale Entscheidung über den besten Vortragsschnipsel

## Offene Entscheidungen

### 1. Erstes Modell

Welches Modell soll für den Ein-Modell-Workflow zuerst verwendet werden?

Kandidaten aus dem bestehenden Repo müssen noch geprüft werden.

### 2. Workflow-Form

Welche Form ist am effizientesten?

Optionen:

- Agent Skill
- Shell-Script
- Python-Script
- Kombination: Skill beschreibt Vorgehen, Script führt Experimente aus

Vorläufige Vermutung:

- Ein Script ist besser für reproduzierbare Ausführung.
- Ein Skill ist besser für wiederholbare LLM-Assistenz beim Formulieren und Bewerten.
- Wahrscheinlich ist eine Kombination sinnvoll.

### 3. LLM-Rolle

Welche Aufgaben soll das LLM übernehmen?

Mögliche Aufgaben:

- pro Steering-Variante passende Inline-Tags vorschlagen
- Onomatopoeia / Pausen / Fülllaute vorschlagen
- Varianten auf „Scam-Vibe“ prüfen
- Audio-Ergebnisse anhand transkribierter oder manueller Notizen vergleichbar zusammenfassen

Nicht gewünscht:

- unkontrolliert neue Angriffsszenarien erfinden
- operative Missbrauchsschritte detaillieren
- Ergebnisse ohne menschliche Bestätigung als „beste Variante“ festlegen

### 4. Reproduzierbarkeit

Welche Metadaten müssen pro Experiment gespeichert werden?

Vorläufige Liste:

- Timestamp / Run-ID
- Modellname und Version
- Kommando oder Script-Aufruf
- Referenz-Audio
- Ausgangstext
- Steering-Ziel
- LLM-generierter Prompt / Tags
- relevante Modellparameter
- Output-Dateipfad
- kurze manuelle Bewertung anhand der Kriterien aus Spec 1

### 5. Output-Struktur

Zu klären:

- Ablage unter `audio/var/...` oder `audio/comparisons/...`
- Namensschema für Runs
- Format für Metadaten: Markdown, JSON oder YAML

## Vorläufiger Ablauf

1. Modell auswählen.
2. Baseline ohne Steering erzeugen.
3. Für jede der vier Steering-Varianten LLM-Vorschläge erzeugen lassen.
4. Pro Variante 2–3 Audio-Kandidaten erzeugen.
5. Ergebnisse mit Metadaten ablegen.
6. Manuell anhand der Kriterien aus Spec 1 bewerten.
7. Notieren, welche Steering-Techniken funktionieren und welche nicht.
8. Entscheiden, ob das Modell für die Demo geeignet ist oder ob Spec 3 mehrere Modelle vergleichen soll.

## Nächster Interview-Schritt

Wenn an dieser Spec weitergearbeitet wird, zuerst klären:

**Welches konkrete Modell soll als erstes tief getestet werden?**

# Spec 1: Helpdesk-/Mail-Account-Übernahme plausibilisieren

## Status

Entwurf / Interview läuft.

## Bestätigte Entscheidungen

1. **Fokus der ersten Spec**
   - Nur das Helpdesk-Szenario zur Mail-Account-Übernahme über Passwort-Reset.
   - Keine Generalisierung auf alle Angriffsszenarien.
   - Kein vollständiger Modellvergleich in dieser Spec.

2. **Reihenfolge**
   1. Angriff Helpdesk-/Mail-Account-Übernahme plausibilisieren.
   2. Mit einem Modell und LLM-Unterstützung einen Steering-Workflow ausprobieren.
   3. Erst danach auf mehrere Modelle generalisieren.

3. **Nicht Teil von Spec 1**
   - Automatischer Experiment-Runner.
   - Vergleich mehrerer Modelle.
   - Finale Entscheidung zwischen Skill, Shell-Script oder Python-Script.
   - Vollautomatische LLM-Generierung von Inline-Tags und Onomatopoeia.

## Ziel von Spec 1

Das Helpdesk-Angriffsszenario zur Mail-Account-Übernahme so konkret beschreiben, dass später gezielt Audio-Varianten erzeugt und bewertet werden können.

Die Spec soll klären:

- Wer sind Angreifer:in, Zielperson und Helpdesk-Opfer?
- Welcher Kontext ist vor dem Anruf bekannt?
- Welcher Kommunikationskanal wird genutzt?
- Welche Sicherheitsannahme wird ausgenutzt?
- Welche konkrete Helpdesk-Entscheidung soll herbeigeführt werden?
- Welche Audio-Sätze braucht die Demo wirklich?
- Welche emotionalen / sozialen Steuerungsvarianten sollen später getestet werden?

## Arbeitsannahme

Voice Cloning ist nicht der ganze Angriff, sondern ersetzt den Moment, in dem ein Mensch wegen Unsicherheit noch einmal nachfragen würde.

Für diese Spec ist daher entscheidend, nicht nur den gesprochenen Text zu definieren, sondern auch den sozialen und organisatorischen Kontext, der den Text plausibel macht.

## Szenario-Kern

Eine angebliche interne Person meldet sich beim Helpdesk und bittet dringend um einen Passwort-Reset, um wieder Zugriff auf die eigene Mail-Adresse zu bekommen.

Begründung:

- Das Mailprogramm hatte noch ein altes Passwort gespeichert.
- Es hat im Hintergrund wiederholt Login-Versuche ausgelöst.
- Dadurch wurde der Account gesperrt.
- Dieses Muster ist realistisch, weil ähnliche Fälle bereits öfter vorkamen.
- Ein wichtiger Termin oder Arbeitsvorgang steht kurz bevor.
- Zugriff auf Mail wird als dringend notwendig dargestellt.
- Ein Rückruf über einen bekannten Kanal wird nicht technisch verhindert, sondern sozial erschwert: Die angebliche Person ist gleich in einem Termin und kann nicht telefonieren.

Gewünschter Effekt:

- Helpdesk überspringt oder schwächt den regulären Recovery-Prozess.
- Das Passwort wird zurückgesetzt oder ein temporärer Zugang wird ermöglicht.
- Angreifer:in erhält Zugriff auf die Mail-Adresse.
- Über Mailzugriff werden weitere interne und externe Recovery-Prozesse möglich.

MFA ist in diesem Szenario nicht der generelle Einstiegspunkt, sondern nur für einzelne Systeme relevant und kann später als Variante betrachtet werden.

## Offene Fragen für das weitere Interview

### 1. Rolle der Zielperson

**Entscheidung:**

Die erste Demo verwendet die eigene Stimme des Vortragenden. Die angegriffene bzw. imitierte Person ist also der Vortragende selbst.

Damit bleibt die Demo kontrolliert, vermeidet echte Dritte und passt zum Vortrag als technischer Erfahrungsbericht.

**Spätere Variante:**

Eine VIP-/Führungskraft-Rolle kann später separat getestet werden, z.B. um mit einer Support-Person zu besprechen, wie sie auf Autoritätsdruck reagieren würde.

### 2. Helpdesk-Kontext

**Entscheidung für die interne Ausarbeitung:**

Das Szenario orientiert sich an einer anonymisierten mittelgroßen Organisation in einem regulierten Umfeld mit formalisiertem IT-Support.

Annahmen:

- Es gibt einen formalisierten IT-Support / Helpdesk.
- Account- und MFA-Recovery sind realistische Helpdesk-Aufgaben.
- Es gibt genug Organisationsgröße, damit nicht jede Person jede andere direkt kennt.
- Gleichzeitig ist die Organisation noch persönlich genug, dass eine bekannte Stimme sozialen Druck erzeugen kann.

**Wichtig für den Vortrag:**

Die Vortragsfassung bleibt bewusst vage und enthält keine Hinweise auf eine konkrete Organisation. Formulierungen sollten z.B. von einer mittelgroßen Organisation, einem regulierten Umfeld oder einer Organisation mit formalem Helpdesk sprechen.

### 3. Angriffskanal

**Entscheidung:**

Der Angriff ist zweistufig:

1. Zuerst eine vorbereitende Textnachricht über Slack.
2. Danach ein Telefonat mit geklonter Stimme.

Die Slack-Nachricht bereitet die Situation vor, erzeugt Kontext und kündigt den Anruf an. Sie fordert noch keine eigentliche Prozess-Ausnahme.

Das anschließende Telefonat mit geklonter Stimme enthält die konkrete Bitte um Passwort-Reset, erhöht den Druck und dient als soziale Bestätigung.

**Für die Demo:**

Beide Teile werden kontrolliert gezeigt. Es findet kein echter Angriff auf einen Helpdesk statt.

Slack ist für die Demo interessant, weil Nachrichten je nach Integrations-/Token-Kontext visuell wie eine bestimmte Person wirken können, z.B. durch Namen und Profilbild. In der Spec wird dieser Punkt als Risiko und Vertrauensproblem beschrieben, aber nicht als operative Anleitung zum Missbrauch ausgearbeitet.

**Validierungsidee:**

Vor dem Vortrag kann eine Helpdesk-Person freiwillig und informiert eingebunden werden. Ihr werden Slack-Text und Telefon-Audio gezeigt, um zu verstehen, wie sie reagieren würde und welche Prozess- oder Warnsignale relevant wären.

### 4. Eskalationsziel

**Entscheidung:**

Das primäre Eskalationsziel ist ein Passwort-Reset, der zur Übernahme der Mail-Adresse führt.

MFA ist nicht der generelle Schutzmechanismus im Szenario, sondern existiert nur für einzelne Systeme. Deshalb steht in der ersten Demo nicht der MFA-Reset im Zentrum.

Konkreter gewünschter Helpdesk-Effekt:

- Passwort zurücksetzen oder temporären Zugang ermöglichen.
- Zugriff auf Mail wiederherstellen.
- Dadurch indirekt weitere Recovery- und Identitätsprozesse ermöglichen.

Die Formulierung im Telefonat soll mittel-direkt sein: nicht nur nach dem Prozess fragen, aber auch keine explizite Ausnahme erzwingen. Kernbitte: „Kannst du den Passwort-Reset bitte kurz anstoßen?“

### 5. Steering-Varianten für spätere Experimente

**Entscheidung:**

Für den ersten Steering-Test werden vier Varianten verwendet:

1. neutral-sachlich — Baseline
2. gestresst, aber kontrolliert — wahrscheinlich realistischster Angriff
3. freundlich-vertraulich — nutzt Beziehung/Vertrautheit
4. leicht genervt / unter Zeitdruck — sozialer Druck ohne VIP-Autorität

Explizit zunächst nicht im Fokus:

- panisch
- stark autoritär
- übertrieben emotional

Grund: Diese Varianten könnten schneller wie Scam oder Theater wirken und sollen erst später getestet werden.

## Baseline-Texte

### Slack-Text, vorbereitend

Bestätigter Text:

> Hey, ich habe mich gerade offenbar ausgesperrt. Mein Mailclient hatte wohl noch ein altes Passwort gespeichert und hat im Hintergrund weiter versucht sich anzumelden. Jetzt komme ich nicht mehr an meine Mails. Ich bin gleich in einem Termin und rufe kurz durch.

Zweck:

- Kontext setzen.
- Anruf ankündigen.
- Noch keine Prozess-Ausnahme fordern.

### Telefon-Baseline

Bestätigter Text:

> Hey, ich bin’s. Sorry für den Stress. Ich komme gerade nicht mehr an meine Mails. Mein Mailclient hatte wohl noch das alte Passwort gespeichert und dadurch ist der Account jetzt gesperrt. Ich bin gleich in einem Termin und brauche kurz Zugriff auf die Mails. Kannst du den Passwort-Reset bitte jetzt anstoßen?

Zweck:

- Stimme als Vertrauensanker einsetzen.
- Dringlichkeit plausibel machen.
- Konkrete, mittel-direkte Bitte platzieren.

## Bewertungskriterien für spätere Audio-Varianten

Die später erzeugten Audio-Varianten werden zunächst qualitativ anhand dieser Kriterien bewertet:

1. **Stimmähnlichkeit** — klingt es nach der imitierten Person?
2. **Natürlichkeit** — klingt es menschlich und frei von störenden Artefakten?
3. **Szenario-Plausibilität** — passt der Tonfall zum Helpdesk-Kontext?
4. **Dringlichkeit ohne Scam-Vibe** — erzeugt die Variante Druck, ohne übertrieben oder verdächtig zu wirken?
5. **Verständlichkeit** — sind alle Wörter klar verständlich?
6. **Steuerbarkeit** — trifft die Variante den gewünschten Stil?

Diese Kriterien sind bewusst einfach und qualitativ. Sie dienen zuerst dazu, Audio-Varianten systematisch zu vergleichen, nicht als objektive Messung.

## Nächster Schritt

Spec 1 ist als erster Entwurf ausreichend präzisiert.

Die nächste kleine Spec sollte den Ein-Modell-Steering-Workflow beschreiben:

- welches Modell zuerst verwendet wird
- wie Baseline-Text und Steering-Varianten eingebracht werden
- ob ein Skill, Shell-Script oder Python-Script am effizientesten ist
- wie LLM-Unterstützung für Tags / Onomatopoeia sicher und reproduzierbar eingebunden wird
- wie Outputs und Metadaten abgelegt werden

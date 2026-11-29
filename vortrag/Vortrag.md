# Voice Cloning: Wenn Stimme kein Vertrauensanker mehr ist

## Arbeitsthese

Voice Cloning ist nicht deshalb gefährlich, weil es perfekte Fälschungen erzeugt.
Es ist gefährlich, weil es einen bisher informellen Vertrauensanker billig, skalierbar und steuerbar macht.

Die Stimme war nie ein sicherer Authentifizierungsfaktor — aber in der Praxis wurde sie oft wie einer behandelt.

> Die Frage ist nicht: „Kann ich die Fälschung erkennen?“
> Die Frage ist: „Warum habe ich der Stimme überhaupt vertraut?“

## Zielgruppe

- Technisch versierte Menschen im CCC-/Datengarten-Umfeld
- Menschen, die Security-Grundlagen verstehen, aber Voice Cloning vielleicht noch
  nicht praktisch gesehen haben
- Keine reine KI-Show, sondern ein technischer Erfahrungsbericht mit
  Threat-Modeling-Brille

## Roter Faden

1. Was ist heute lokal mit Voice Cloning möglich?
2. Welche sozialen und organisatorischen Sicherheitsannahmen brechen dadurch?
3. Welche Angriffe werden dadurch plausibler, billiger oder skalierbarer?
4. Welche Verteidigungen funktionieren wirklich?

Kernsatz:

> Voice Cloning ersetzt nicht den ganzen Angriff. Es ersetzt den Moment, in dem
> ein Mensch nochmal nachfragen würde.

---

# Grobe Struktur

## 1. Einstieg: Stimme als soziales Sicherheitsgefühl

- Stimme fühlt sich persönlich an.
- Stimme fühlt sich schwer fälschbar an.
- In der Praxis nutzen Menschen Stimme oft als informelle Authentifizierung:
  - „Das klingt wie meine Chefin.“
  - „Das ist eindeutig mein Kind.“
  - „Das ist der Admin, den kenne ich.“
- Problem: Dieses Gefühl war nie kryptographisch belastbar.
- Neu ist: Die Fälschung wird billig, lokal, schnell und steuerbar.

Möglicher Einstiegssatz:

> Eine Stimme war nie ein Passwort. Aber viele Prozesse behandeln sie so.

## 2. Was ich ausprobiert habe

Kurzer technischer Erfahrungsbericht:

- Lokale Voice-Cloning-/TTS-Modelle
- Referenzaufnahme einer Stimme
- Generierung neuer Sätze mit ähnlicher Stimme
- Steering:
  - ruhig
  - panisch
  - autoritär
  - vertraulich / flüsternd
  - warm / freundlich
- Vergleich verschiedener Modelle aus dem Experimentier-Setup
- Grenzen:
  - Artefakte
  - Aussprache
  - Akzent
  - Rechenzeit
  - schlechte Klone
  - Modellabhängigkeit

Wichtig: Nicht überverkaufen. Gerade für CCC-Publikum offen zeigen, was gut und
was schlecht funktioniert.

## 3. Live-Demo: harmlose Capability-Demo

Ziel: Erst zeigen, was technisch möglich ist, ohne direkt in Angriffslogik zu
springen.

Mögliche Demo-Reihenfolge:

1. Originalaufnahme, ca. 10–20 Sekunden
2. Clone spricht neutralen neuen Satz
3. Gleicher Clone mit verschiedenen Styles:
   - ruhig und sachlich
   - panisch / gestresst
   - autoritär
   - vertraulich / leise
4. Kurze Einordnung: Die Fälschung muss nicht perfekt sein, wenn der Kontext
   plausibel ist.

Möglicher Demo-Satz:

> Hallo Datengarten, ich bin eine synthetisch erzeugte Stimme. Dieser Satz wurde
> nicht von der echten Person gesprochen.

## 4. Publikumsstimmen und Aufzeichnung als eigenes Threat Model

Wichtiger Hinweis für den Vortrag:

- Der Talk wird aufgezeichnet.
- Dadurch kann nicht nur die Stimme des Speakers, sondern auch jede Stimme aus
  Publikumsfragen später als Referenzmaterial dienen.
- Schon eine Nachfrage aus dem Publikum kann Trainings- oder Referenzmaterial
  erzeugen.

Möglicher Hinweis zu Beginn:

> Wenn ihr später Fragen stellt: Eure Stimme ist dann eventuell Teil der
> Aufzeichnung. Mit den Techniken aus diesem Vortrag kann auch daraus wieder
> Referenzmaterial werden. Das ist kein Grund zur Panik, aber es ist ab jetzt
> Teil des Threat Models.

### Freiwillige Stimmen

Für öffentliche Demo nur sehr vorsichtig:

- freiwillig
- vorher explizit erklären
- lokale Verarbeitung
- keine Cloud!
- Rohdaten werden nach dem Vortrag gelöscht
- keine Veröffentlichung der Rohdaten
- Erst nach dem die Aufzeichnung beendet ist

Aber ehrlich bleiben:

> Löschen schützt nur gegen meine Kopie. Es schützt nicht gegen das, was im Raum
> hörbar war.
> Jeder der Anwesenden hat mehrere Mikrofone am Körper. (Telefon, Uhr, Kopfhörer, Laptop, …)

Pragmatischer Plan:

- Für den aufgezeichneten Talk: Angriffsbeispiele mit eigener Stimme oder
  synthetischer Persona.
- Optional danach: nicht aufgezeichneter Praxisteil mit freiwilligen Personen.
- Nicht „off the record“ versprechen, sondern: „nicht aufgezeichneter Praxisteil“.

## 5. Warum das sicherheitstechnisch relevant ist

Voice Cloning ist selten der ganze Angriff. Es ist ein Verstärker.

Typische Angriffskomposition:

1. Angreifer hat Kontext:
   - Name
   - Rolle
   - Beziehung
   - aktueller Anlass
   - Mail/Chat-Verlauf
2. Angreifer erzeugt plausible Stimme.
3. Stimme bestätigt nur noch eine bereits vorbereitete Geschichte.
4. Opfer überspringt Rückfrage oder Prozess.

Kernsatz:

> Der Angriff ist nicht: KI redet fünf Minuten perfekt.  
> Der Angriff ist: KI liefert zwölf Sekunden soziale Autorität.

---

# Hauptdemo: MFA-/Passwort-Reset über Helpdesk

## Warum diese Demo?

MFA-/Passwort-Reset ist als Angriff besonders stark, weil er fast alle anderen
Sicherheitsmechanismen indirekt aushebeln kann.

- Viele Organisationen hängen an der E-Mail-Adresse.
- E-Mail ist oft Recovery-Kanal für weitere Dienste.
- SSO hängt an E-Mail / Identity Provider.
- Nach Accountübernahme wirkt der Angreifer intern legitim.
- Der Angriff richtet sich nicht gegen Kryptographie, sondern gegen Recovery.

Kernsatz:

> Voice Cloning greift nicht MFA an. Es greift den Menschen an, der MFA
> zurücksetzen darf.

Oder:

> Ein sicherer MFA-Prozess braucht einen mindestens genauso sicheren
> Recovery-Prozess. Sonst ist Recovery der eigentliche Login.

## Demo-Szene

Folie / Kontext:

```text
09:12 — Telefon / interner Chat

„Hi, hier ist [Name].
Ich bin gleich in einem wichtigen Termin und komme nicht mehr in meinen Account.
Mein Mailprogramm hatte offenbar noch das alte Passwort gespeichert und hat im
Hintergrund so lange weiterprobiert, bis die Passwortsperre ausgelöst wurde.
Beim Umzug aufs neue Handy hängt jetzt außerdem der Authenticator.

Kannst du Passwort und MFA einmal zurücksetzen? Ich brauche nur kurz Zugriff,
damit ich in den Termin komme. Bitte nicht auf der alten Nummer anrufen, die SIM
ist gerade im kaputten Gerät.“
```

Audio mit geklonter eigener Stimme:

```text
Hey, ich bin’s. Sorry für den Stress. Ich komme gerade nicht mehr in meinen
Account. Mein Mailprogramm hatte wohl noch das alte Passwort und hat im
Hintergrund die Sperre ausgelöst. Und beim Umzug aufs neue Handy hängt jetzt
auch noch der Authenticator.

Kannst du Passwort und MFA einmal zurücksetzen? Ich muss in zehn Minuten in den
Termin und sonst blockiert gerade alles. Danke dir.
```

## Analyse der Demo

Was wird ausgenutzt?

- bekannte Stimme
- Zeitdruck
- extrem plausible Alltagssituation
- Passwort-Lockouts passieren ständig und wirken deshalb nicht verdächtig
- technischer Vorwand, der zu bekannten Helpdesk-Tickets passt
- kleine Bitte mit großem Effekt
- Helpdesk will helfen
- Rückruf über bekannten Kanal wird aktiv verhindert
- Autoritätsgefälle, wenn angeblich Führungsperson betroffen ist

Was passiert nach erfolgreichem Reset?

```mermaid
flowchart TD
    A[Voice Clone] --> B[Helpdesk überzeugt]
    B --> C[MFA Reset]
    C --> D[Mailzugriff]
    D --> E[Passwort-Resets]
    D --> F[Interne Identität]
    F --> G[Social Engineering mit echtem Account]
    E --> H[Cloud / Git / HR / Finance]
```

Takeaway:

> Der gefährliche Moment ist nicht der Fake-Anruf. Der gefährliche Moment ist der
> legitime Recovery-Prozess danach.

---

# Weitere Angriffsszenarien

## Privatpersonen

Nicht nur „Entführung“ oder Hollywood-Szenen. Wahrscheinlicher sind kleine,
plausible Ausnahmen unter Stress.

### Neue Nummer / kaputtes Handy

- „Mama, mein Handy ist kaputt, speicher diese Nummer.“
- Danach folgt WhatsApp-/Signal-Betrug.
- Voice Clone dient als initiale Vertrauensbestätigung.

### Code-Abgriff

```text
Hey, ich komme gerade nicht in meinen Account. Du bekommst gleich einen Code.
Kannst du mir den kurz sagen?
```

Warum plausibel:

- kleine Handlung
- wenig gefühltes Risiko
- vertraute Stimme
- Zeitdruck

### Notfall mit emotionalem Druck

- Unfall
- Krankenhaus
- Urlaub
- verlorenes Handy
- „Bitte sag erstmal niemandem was“

Wichtige Muster:

- Isolation
- Scham
- Angst
- Zeitdruck
- Bitte um kleine, konkrete Handlung

## Unternehmen

### Process Override

```text
Ich weiß, normalerweise brauchen wir zwei Freigaben, aber der Deal platzt in 20
Minuten. Ich übernehme die Verantwortung.
```

Angriffsziel ist nicht nur Geld, sondern das temporäre Ausschalten von Prozessen.

### Hybrid-Angriff: Mail + Stimme

1. Opfer bekommt scheinbar legitime Mail.
2. Kurz danach kommt ein Anruf mit geklonter Stimme.
3. Stimme sagt nur: „Ja, ist von mir, bitte mach das.“

Die Stimme beseitigt den letzten Zweifel.

### Incident-Response-Manipulation

Besonders relevant für technische Teams:

- „Nimm den Server nicht offline.“
- „Schick mir schnell die Logs.“
- „Rotation der Secrets bitte erst später.“
- „Kommunikation nach außen bitte stoppen.“

Gefährlich, weil während eines Incidents ohnehin Stress und Chaos herrschen.

### Interne Desinformation

- angebliche Sprachnachricht von Führungskraft
- falsche Projektentscheidung
- falsche Anweisung
- Rufschädigung
- Machtspielchen
- gezieltes Säen von Misstrauen

## Communities, Vereine, politische Gruppen

Nicht nur Unternehmen sind betroffen.

- Hackspaces
- Vereine
- Aktivist:innen
- Orga-Teams
- politische Gruppen

Mögliche Angriffe:

- „Die Veranstaltung ist abgesagt.“
- „Person X hat uns verraten.“
- „Bitte gib diesem Account Zugriff.“
- „Lösch die Veröffentlichung, es gibt ein rechtliches Problem.“

Hier wirkt Voice Cloning besonders stark, weil viele Gruppen über informelle
Vertrauensbeziehungen funktionieren.

---

# Verteidigung

## Grundsatz

Nicht versuchen, Menschen zu besseren Deepfake-Detektoren zu machen.

> Wenn die Verteidigung lautet „wir hören schon, ob es echt ist“, haben wir
> verloren.

Stattdessen:

> Vertrauen muss von Stimme und Bauchgefühl zu überprüfbaren Prozessen wandern.

## Privat

- Keine Zahlungen nur aufgrund eines Anrufs.
- Keine Codes weitergeben.
- Rückruf über bekannte Nummer.
- Bei neuer Nummer besonders misstrauisch sein.
- Familien-Codephrase / Challenge-Response.

Beispiel:

- Trigger: „Ich rufe jetzt die Polizei.“
- Erwartete Antwort: „Kichererbsenente.“

Vorteil: Der Trigger klingt nicht offensichtlich wie eine Passwortfrage.

Wichtig:

- vorher vereinbaren
- einfach halten
- gelegentlich erinnern
- nicht im echten Notfall erst erklären müssen

## Unternehmen

### MFA-/Passwort-Reset

MFA-/Passwort-Reset nie allein aufgrund von Stimme erlauben.

Mögliche Kontrollen:

- Rückruf über hinterlegte Nummer
- zweiter bestätigter Kanal
- keine Nummer akzeptieren, die im Gespräch neu genannt wird
- Wartefrist bei Hochrisiko-Accounts
- Vier-Augen-Prinzip für Admins und Führungskräfte
- Reset erzeugt Alert an User und Security
- Recovery-Codes / Hardware-Keys / Breakglass-Prozesse sauber designen
- klare Dokumentation, wann Reset erlaubt ist
- keine VIP-Ausnahmen

### Helpdesk muss Nein sagen dürfen

Sehr wichtiger organisatorischer Punkt:

> Der Helpdesk muss nicht nur einen Prozess haben. Er muss regelmäßig üben,
> unter Druck im Prozess zu bleiben.

Konkrete Übung:

- Führungskräfte rufen testweise beim Helpdesk an.
- Sie erzeugen realistischen Druck:
  - dringend
  - wichtig
  - Kundentermin
  - Vorstand
  - „Ich übernehme die Verantwortung“
- Erfolgreich ist die Übung nur, wenn der Helpdesk Nein sagt, sobald der Prozess
  verlassen werden soll.

Kulturfrage:

- Helpdesk darf „Nein“ sagen.
- Helpdesk wird für korrektes Eskalieren belohnt.
- Führungskräfte dürfen Prozessverletzungen nicht einfordern.
- „Ich bin wichtig“ darf kein Authentifizierungsfaktor sein.

Möglicher Satz:

> Ein Helpdesk, der VIP-Druck nicht abwehren darf, ist kein Sicherheitsprozess,
> sondern eine höfliche Hintertür.

### Zahlungs- und Freigabeprozesse

- Stimme nie als alleinige Autorisierung.
- Keine Prozessausnahmen per Audio/Video.
- Zahlungsfreigaben nur über definierte Kanäle.
- Rückbestätigung über zweiten Kanal.
- Kritische Freigaben müssen asynchron überprüfbar sein.

### Kommunikation und Identität

- Signierte Kommunikation für kritische Anweisungen.
- Authentisierte E2E-Kommunikation, wo sinnvoll.
- Aber: Verschlüsselung allein löst nicht alle Probleme.
- Auch in verschlüsselten Kanälen können kompromittierte Accounts oder falsch
  eingeladene Personen agieren.

Wichtig ist die Kombination aus:

- Kanal
- Identität
- Gerät
- Rolle
- Prozess
- Freigabehistorie

---

# Mögliche Dramaturgie

## Variante A: Technischer Erfahrungsbericht mit Threat Modeling

1. Einstieg: Stimme war nie Kryptographie
2. Kurzer Überblick: lokale Modelle und Setup
3. Harmlose Live-Demo
4. Steering-Demo: ruhig / panisch / autoritär
5. Hauptdemo: MFA-Reset beim Helpdesk
6. Analyse: Welche Annahmen sind gebrochen?
7. Weitere Angriffe: privat, business, communities, incident response
8. Verteidigung: Prozesse statt Stimmerkennung
9. Optional: nicht aufgezeichneter Praxisteil
10. Fazit

## Variante B: Vom harmlosen Clone zur kompromittierten Organisation

1. „Hallo Datengarten“ — harmloser Clone
2. Gleiche Stimme mit Dringlichkeit
3. Helpdesk-Anruf
4. MFA-Reset
5. Mailzugriff
6. Interne Lateralmovement-/Social-Engineering-Kette
7. Warum klassische Awareness hier nicht reicht
8. Wie Recovery-Prozesse neu gedacht werden müssen

---

# Offene Demo-Planung

## Öffentlicher aufgezeichneter Teil

- Eigene Stimme verwenden.
- Harmlose Beispiele zeigen.
- Eine kontrollierte Angriffsdemo zeigen: MFA-/Passwort-Reset.
- Keine echten Namen von Mitarbeitenden oder Firmenprozessen verwenden.
- Keine Publikumsstimmen für kompromittierende Inhalte.

## Nicht aufgezeichneter Praxisteil danach

- Aufzeichnung explizit stoppen.
- Freiwillige Teilnahme.
- Noch einmal erklären:
  - lokale Verarbeitung
  - keine Cloud
  - Löschung der lokalen Dateien
  - keine absolute Garantie gegen Mitschnitte im Raum
- Eher technische Experimente als Angriffsskripte mit echten Identitäten.

---

# Mögliche Schlussfolie

Voice Cloning bedeutet nicht, dass wir niemandem mehr trauen können.

Es bedeutet:

- Stimme ist kein Authentifizierungsfaktor.
- Dringlichkeit ist ein Warnsignal.
- Recovery-Prozesse sind Hochrisiko-Prozesse.
- Helpdesks müssen Nein sagen dürfen.
- Vertrauen braucht überprüfbare Protokolle.

Schlusssatz:

> Nicht Panik. Protokolle.

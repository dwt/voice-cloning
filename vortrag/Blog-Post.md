# Worum geht's: Eine Stimme zu klonen ist jetzt einfach – was kann man tun?

Beim [Khaos-im-Kiez-Event habe ich einen Vortrag mit Beispielen zu diesem Thema gehalten](https://media.ccc.de/v/kik-v01-14-drei-sekunden-audio-um-jede-stimme-zu-klonen#t=519). Hier fasse ich die Ergebnisse noch mal zusammen. Das [Git-Repo](https://github.com/dwt/voice-cloning) enthält den gesamten verwendeten Code.

Kleine KI-Modelle für Text-to-Speech (TTS), die man selbst ausführen kann, werden immer besser darin, Stimmen zu kopieren.

Dafür reichen schon 3–5 Sekunden Audio von einer Person. Man findet es auf Social Media, ruft an und gibt vor, sich verwählt zu haben, oder nutzt den Anrufbeantworter, um an eine Stimmprobe zu kommen.

Mit der geklonten Stimme kann man im Unternehmen Prozesse angreifen, bei denen der Klang der Stimme noch als Identitätsnachweis ausreicht. Zum Beispiel beim Zurücksetzen des E-Mail-Passworts. Je nach Firmen-Setup bekommt man damit Zugriff auf das Single Sign-on oder kann weitere Passwörter zurücksetzen.

Beispiel 1: „Hallo, ich bin gerade beim Kunden. In fünf Minuten geht mein Meeting los und ich komme nicht mehr an meine E-Mails. Könnt ihr bitte mein E-Mail-Passwort auf fnord123 zurücksetzen?“

Admins sind auch Menschen. Wenn vermeintlich die Chefin anruft und das Meeting gleich beginnt, wird aus Hilfsbereitschaft schnell ein Passwort zurückgesetzt.

Im Unternehmen geht es um Zugangsdaten. In der Familie kann dieselbe vertraute Stimme direkt Geld kosten:

Beispiel 2: „Liebe Mama, ich hatte gerade in Spanien einen Unfall und kann die Werkstatt nicht bezahlen. Kannst du so lieb sein und 3360 € auf das Konto der Werkstatt überweisen: 1234567890? Ich überweis es dir später zurück!“

Viele meiner Angehörigen sind sehr hilfsbereit. Wie viele würden das machen? Hoffentlich wenige, aber das Geld wäre dann weg.

# Was kann man machen?

1. *Vorher besprechen*: Erklärt euren Angehörigen, warum eine vertraute Stimme kein Beweis für die Identität mehr ist.
1. *Zweite Kontaktwege schaffen*: Kümmert euch vorher darum, dass ihr eure Angehörigen über einen sicheren Kanal erreichen und ihre Kontakte verifizieren könnt. [Signal](https://signal.org/de/download/) oder [Matrix](https://matrix.org/try-matrix/) sind dafür gute Möglichkeiten.
1. *Einfache Regeln*: Wenn jemand Geld will – besonders dringend –, erst mal Zeit nehmen und die Bitte prüfen. Ruft die Person über eine bekannte Nummer an oder schreibt ihr in einem Chat, den ihr bereits mit ihr nutzt und dessen Kontakt ihr kennt. Der Angriff lebt davon, dass eine vertraute Stimme und künstliche Dringlichkeit Druck erzeugen.
1. *Wenn das nicht reicht*: Vereinbart gemeinsam einen weiteren Kontaktweg oder eine Rückfrage mit einer Antwort, die nur ihr kennt.
1. *Wenn ihr die Person nicht zurückrufen könnt*: Fragt nach gemeinsamen Erlebnissen, über die nichts öffentlich zu finden ist. Oder flechtet beiläufig etwas Falsches ein, etwa eine erfundene Person oder Beziehung, und achtet darauf, ob die Gegenseite den Fehler bemerkt. Beides kann einen Betrug aufdecken. Eine passende Antwort beweist aber nicht, dass der Anruf echt ist. Im Zweifel überweist kein Geld, bis ihr die Person auf einem bekannten Weg erreicht habt.

Wenn ein Angehöriger vergesslicher wird und sich am Telefon leicht unter Druck setzen lässt, reichen solche Absprachen irgendwann vielleicht nicht mehr. Dann kann es nötig sein, unbekannte Anrufe auf dem Telefon stummzuschalten oder zu filtern. Android und iOS bieten dafür Möglichkeiten. Wichtig ist, vorher zu klären, wie etwa Arztpraxen und andere wichtige Kontakte die Person weiterhin erreichen können.

Das alles ist leider nötig, weil Stimmen jetzt sehr einfach nachzuahmen sind.

# TODO:
- [ ] Audiobeispiele verlinken (mit Inline-Player!)

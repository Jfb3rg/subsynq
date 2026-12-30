# Moln-GPU

Molnkörning är ett valfritt alternativ till lokal bearbetning. SubSynq hyr
en GPU-server för taligenkänning, översättning och granskning. Funktionen
är under utveckling; en godkänd körning garanterar inte en felfri undertext.

## Före första körningen

1. Skapa eget konto och ordna betalning hos en leverantör som stöds i
   **Inställningar → Moln-GPU** (Vast.ai eller Runpod).
2. Ange leverantörens API-nyckel i inställningarna. Publicera aldrig nyckeln
   i Git, skärmbilder eller loggar.
3. Välj GPU, minnesstorlek, plats och kostnadsgräns. Kontrollera att servern
   har tillräckligt med GPU-minne och disk för de valda modellerna.
4. Läs priset och bekräftelsen före start. Börja med ett kort klipp som du
   har rätt att behandla.

Workern behöver internet till leverantören och den hyrda servern. Nycklar
och lokala inställningar finns i den beständiga konfigurationen och följer
inte med en Git-klon eller Docker-image.

## Jobb och molnsession

Välj **Starta molnsession** och granska kostnadsplanen. Bekräfta villkoren
för just den hyran. Ett jobb eller ett nytt försök startar aldrig en ny hyra
på egen hand. Ett jobb som kräver moln-GPU väntar i kön tills sessionen är
redo. Installation och modellhämtning på den hyrda servern ingår i hyrtiden.

Om leverantörens hälsokontroll tillfälligt uteblir kan översättningen
vänta i upp till 90 sekunder på en ny kontroll av samma server och pris.
Hyrtiden fortsätter under väntan. Sparade översättningsutkast ligger på
hemservern. De kan återanvändas först när den nya körningen har verifierat
att modell, körsätt och underlag matchar.

Ett nytt jobb får bara använda en ledig server med bekräftad hälsa och
godkänt pris från de senaste 90 sekunderna. Andra körbara lokala jobb kan
gå före medan molnjobbet väntar. Om modellavlastningen misslyckas begär
SubSynq att servern stängs.

Flera jobb kan använda samma server och modeller. Välj **Stoppa molnsession**
när du är klar. Ett pågående jobb får avslutas först. Efter en timme utan
jobb begär programmet också att servern ska stängas.

Om status är **Ej bekräftad** eller **Okänd** kan debiteringen fortsätta.
Kontrollera servern i leverantörens kontrollpanel och använd **Kontrollera
igen** i SubSynq. En ny hyra kan vara spärrad tills den gamla är utredd.

## Kostnad

Leverantörens aktuella priser och faktiska debitering gäller.
Kostnadsplanen i SubSynq är en uppskattning, inte ett fast pris eller en
kontogräns. GPU-hyra, disk, dataöverföring och kvarvarande lagring kan
kosta separat. Kontrollera resurser och saldo hos leverantören efteråt.

## Data och anslutning

Den dialogtext och det ljud som behövs skickas till den hyrda servern. Vid analys av ett helt ljudspår kan det innebära hela det valda ljudspåret.
Behandla även filnamn och jobbmetadata som uppgifter som kan förekomma där.
Välj lokal körning om materialet inte får lämna din värd.

Molnkedjans anslutning använder HTTPS med ett nytt kortlivat certifikat
per hyra; workern kontrollerar just det certifikatet. Leverantörens API
nås över HTTPS. Krypterad överföring hindrar inte den hyrda servern eller
dess administratör från att behandla de skickade uppgifterna.

## Modeller och felsökning

Valt moln-GPU-läge gäller även KB-Whisper för svenska, NB-Whisper för norska, tamilmodellen och Silero VAD när de används. Talintervallsanrop skickas till molnservern och Silero kräver CUDA. Översättnings- och granskningsmodeller måste vara helt laddade på GPU före textgenerering. Saknas rätt backend stoppas jobbet; ingen lokal CPU-modell används som reserv.

- Se [README](README.md#modeller-och-körsätt) för produktionsmodeller.
  Större molnmodeller kan väljas separat; automatvalet beror på GPU-minnet.
  Modellernas egna licenser gäller även på hyrda servrar.
- Lämna `SUBSYNQ_CLOUD_IMAGE` tom. I 0.8.590 spärras starten av en ny
  molnsession om en egen avbild har valts. Ta bort valet och återskapa
  worker-containern när alla jobb och hyror har avslutats. Kontrollera sedan
  kostnadsplanen på nytt.
- Avsluta pågående hyror innan du byter version. Molntjänstens paket måste stämma med workern. Överföringens totala tidsgräns beror på filstorleken och är högst två timmar. Kontrollera att hyran verkligen har avslutats även om ett jobb avbrutits.
- Kontrollera hårdvaruval, API-nyckel, saldo, tillgängliga erbjudanden,
  nätverk och det konkreta felmeddelandet innan ett nytt försök.
- Vid minnesbrist: kontrollera vilka modeller och steg som faktiskt var
  laddade. Mer VRAM garanterar inte bättre avlyssning eller översättning.
- Molnkörning använder samma grundläggande kvalitetskontroller som lokal
  körning. Sänk inte kraven för att få en viss fil godkänd.
- Dela bara avidentifierade felbeskrivningar: inga nycklar, adresser,
  bibliotekssökvägar, medietitlar eller egna körningsrapporter.

Leverantörernas dokumentation: [Vast.ai](https://docs.vast.ai/) och
[Runpod](https://docs.runpod.io/).

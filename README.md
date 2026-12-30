# SubSynq

Skapa svenska AI-undertexter till filmer, serieavsnitt och klipp med ett
Docker-baserat webbgränssnitt. SubSynq läser ljudet, översätter dialogen,
granskar resultatet och sparar en SRT-fil bredvid videon.

[Kom igång](#kom-igång) · [Användning](#användning) · [Lagring](#lagring) · [Dokumentation](#dokumentation)

> **Under utveckling.** En färdig körning betyder att programmets kontroller
> har passerat; kontrollera undertexten mot ljudet innan du betraktar den som
> godkänd.

## Nytt i 0.8.590

Kön, biblioteket och jobbrapporten visar resultat för varje målspråk. En tidigare godkänd undertext skyddas om en ny körning ger ett osäkrare resultat. Rapporten visar bland annat ord som inte kunde tidsättas och vilka delar av ljudet som kontrollerades. Språkstödet varierar och även granskade texter kan innehålla fel.

Skanna om biblioteket om äldre poster med flera ljudspår saknar uppgifter om original och dubbning. Ett manuellt valt spår har företräde. Kontrollera valet om jobbet stoppas för att spåret inte kan verifieras.

Korta repliker från samma talare kan visas tillsammans när det ger bättre lästid. I Compose kan du stänga av detta med `SUBSYNQ_SAFE_JOIN=0`. De tre försöken `SUBSYNQ_READER_GROUPS`, `SUBSYNQ_LABEL_GROUPS` och `SUBSYNQ_REPAIR_BATCH` är avstängda från början. Se [ändringarna](CHANGELOG.md) och [valfri minnesmätning](docs/engine-pressure.md).

## Återuppta översättning

Under **Inställningar → Modeller → Återuppta översättning** finns två
val. Ändra dem när kön är ledig. Båda är avstängda från början.

* **Spara och återanvänd matchande utkast** kan spara tid om en översättning
  avbryts av ett tekniskt fel. Slå på valet före körningen. Starta sedan
  ett nytt jobb för samma video om körningen avbryts. SubSynq kontrollerar
  underlaget, återanvänder matchande svar och granskar texten på nytt.
  Utkasten sparas privat på hemservern i högst sju dygn efter att
  jobbet avslutats med ett tekniskt fel. Tiden börjar inte löpa medan
  jobbet pågår eller står i kö, även om det återköats efter en omstart.
  Du kan rensa dem utan att ta bort en färdig undertext.
* **Vänta på översättningsmotorn vid tillfälliga fel** kan ge motorn tid
  att återhämta sig. Om det är oklart om en fråga redan skickats stoppas
  översättningen för att undvika dubbla anrop.

## Ordtider vid överlapp

När två ljudfönster innehåller samma ord kan deras ordtider skilja sig
något. Om det skapar ett litet överlapp kan SubSynq nu använda ett helt
tidsintervall från en av läsningarna och fortsätta textningen. Orden
behålls. Om tiderna fortfarande krockar stoppas jobbet.

## Språkkontroll och prestanda

En kort passage med osäkert språk kan nu markeras som en lucka i rapporten
så att resten av textningen kan fortsätta. Det kräver att den övriga
dialogen redan är tidsatt och att alla kontroller av passagen är klara.
SubSynq fyller inte i ord som saknar stöd i ljudet.

När du kör lokalt på CPU anpassas antalet trådar för taligenkänningen till
tillgängliga resurser. Om du använder Docker Compose kan du välja att låta
Qwen dela en modelladdning mellan närliggande språk- och ordkontroller.
Sätt `SUBSYNQ_REUSE_SERVICE=identify` i `.env` för att aktivera det för
både worker och Qwen. Standardvärdet är `0` (av).

Öppna **Prestanda** på ett jobb för att se vilka moment som tog tid och när
modeller laddades. Äldre jobb kan sakna mätvärden. Vid en filkonflikt
uppdaterar du biblioteket innan du försöker igen. En befintlig undertext
kan ha ändrats sedan sidan öppnades.

Om en molnhyra inte går att bekräfta som avslutad kan kostnader fortfarande
uppstå. Kontrollera hyran hos leverantören innan du försöker starta en ny.
Se [ändringshistoriken](CHANGELOG.md) för fler nyheter.

## Vad du kan göra

- Bläddra bland **Filmer**, **Serier** och **Extra**, med serieavsnitt grupperade i säsonger.
- Skanna bibliotekets video-, ljud- och undertextspår och se undertexttäckning.
- Skapa svenska AI-undertexter och välja en extra engelsk undertext i inställningarna.
- Markera flera filer i biblioteket och köa undertexter eller ta bort AI-undertexter på en gång.
- Följa jobb i kön, avbryta en körning och se historik och fel i loggen.
- **Köra om** en avslutad körning och **ta bort en AI-undertext** direkt från Kö-sidan (med bekräftelse).
- Se **osäkra repliker** för en färdig undertext: rader där ljudet var otydligt eller granskningen tvekade listas med källtext, svensk text och orsak, så att du vet vad du ska kontrollera.
- Starta en **molnsession** när du kör flera jobb på hyrd GPU: modellerna laddas ner en gång och servern stängs när du trycker Stopp (eller efter en timme utan jobb).
- **Städa undertexter:** hitta gamla eller trasiga `.srt`-filer (andra än SubSynqs egna, tomma eller med fel teckenkodning, dubbletter, undertexter vars video bytts ut) och flytta dem till en återställbar papperskorg.
- Välja hårdvara och tema i webbgränssnittet.

## Kom igång

Projektet byggs från källkod med Docker Compose, på Unraid och på andra Docker-värdar:

```bash
git clone https://github.com/Jfb3rg/subsynq.git
cd subsynq
cp .env.example .env        # ange port, användare, adress och dina mediamappar
mkdir -p data/config data/models data/movies data/tv data/extra
docker compose up -d --build
```

Öppna sedan `http://<värdens adress>:8765`. **Första starten hämtar AI-modellerna
automatiskt**. Följ hämtningen längst ned på **Inställningar → Modeller**.

Så här ställer du in `.env` på Unraid:

| Inställning | Värde på Unraid |
| --- | --- |
| `SUBSYNQ_UID` / `SUBSYNQ_GID` | `99` / `100` (Unraids användare `nobody:users`, som oftast äger media) |
| `SUBSYNQ_MOVIES_PATH`, `SUBSYNQ_TV_PATH`, `SUBSYNQ_EXTRA_PATH` | dina mediamappar, t.ex. `/mnt/user/media/film`; mapparna måste finnas |
| `SUBSYNQ_BIND_IP` | `0.0.0.0` för att nå gränssnittet från andra enheter i hemmanätverket (standard `127.0.0.1` når bara själva värden) |

Kloning och `data/` bör ligga på en disk med gott om plats, till exempel under
`/mnt/user/appdata/subsynq`. Mediamapparna måste vara skrivbara för användaren ovan.
Webbgränssnittet saknar inloggning: exponera aldrig porten mot internet.
**Installera med Unraid-mallar i stället:** de fyra mallarna och en steg-för-steg-guide
finns i [unraid/](unraid/README.md). GitHubs [publiceringsflöde](.github/workflows/publish.yml)
testar källkoden och publicerar Docker-imager. Se arbetsgångens resultat och
releaser för publicerade versioner.

Du behöver Docker med Compose v2 och befintliga mediamappar. Räkna med **närmare
100 GB ledigt** om du vill kunna texta alla språk; bara grundmodellerna och de språk du
väljer hämtas (se [Välj språk](#välj-språk)). AI-körningen behöver också tillräckligt ledigt RAM för
modellerna **utöver andra appar på värden**. Containrarnas minnestak är inte
en garanti för att värdens minne räcker.

Installationen består av fyra tjänster:

| Tjänst | Uppgift |
| --- | --- |
| `subsynq` | Webbgränssnitt, bibliotek och jobbkön |
| `worker` | Jobbmotor, Whisper och filhantering |
| `qwen-asr` | Qwen-kontroller av osäker dialog och ordtider |
| `translate-engine` | Gemma för översättning, granskning och rättning |

## Användning

1. Öppna webbgränssnittet på installationens valda adress och port.
2. Välj hårdvara under **Inställningar** och skanna biblioteket.
3. Öppna en film, ett avsnitt eller ett klipp och välj **Skapa undertext**.
4. Följ arbetet under **Kö**. Vid fel visar historiken orsaken; varje avslutad körning kan köras om.
5. Öppna den skapade undertexten och kontrollera text och tider mot videon. Står det
   **Visa osäkra repliker** vid jobbet, börja med de raderna.

I **Filmer**, **Serier** och **Extra** kan du växla mellan lista, kort och
kompakt vy. Sök och filtrera i varje bibliotek och spara egna inställningar
under **Mina vyer**. Öppna en titel för att se filinformation och jobbhistorik.
Omslag hämtas när objekten syns. Kompakt vy hoppar över bilderna.

### Omslag

Under **Inställningar → Mediasystem → Omslag** väljer du bildkällor och
deras ordning. Lokala bilder har förtur från början. En film kan till exempel
ha en bild med samma filnamn följt av `-poster.jpg`. En serie kan ha
`poster.jpg` i seriens mapp och `season01-poster.jpg` för första säsongen.
Om en säsong saknar egen bild används seriens omslag när det finns.

Du kan välja en videobild när omslag saknas eller dölja avsnittsbilder för
att slippa se handlingen i förväg. Öppna en titel för att se varifrån
bilden kommer och hämta om den. Bilderna lagras tillfälligt i minnet.

Emby, Radarr, Sonarr och TMDB är valfria och avstängda från början.
Aktivera lösenord under **Säkerhet** för att använda nätkällor. Ange adress,
API-nyckel och motsvarande rotmappar för den tjänst du vill använda.
Välj betrodda servrar och använd HTTPS när det går. Testa anslutningen,
aktivera källan och spara. TMDB använder ett lästoken och identifierare
från NFO-filer. Läs villkoren i inställningarna innan du aktiverar TMDB.

I **Serier** når sökningen även stängda säsonger. Öppna säsongen för att
markera avsnitt. Massval omfattar de synliga avsnitten i öppna säsonger.

Är ljudet otydligt på några repliker (till exempel musik under talet) läses de om
med tre modeller. Det som fortfarande är oklart behålls med den bästa läsningen och
listas som osäkra repliker; hela filen nekas bara om mer än en tredjedel av
replikerna är oklara.

**Nödlösning med OpenSubtitles (avstängd som standard):** under **Inställningar →
Allmänt** kan du ange nyckel, användarnamn och lösenord för OpenSubtitles.com. Knappen
**Hämta från OpenSubtitles** finns då på filens rad i Filmer, Serier och Extra och vid
underkända körningar i kön; den kan också köras automatiskt när en AI-undertext underkänns.
En svensk undertext hämtas bara om den hör till exakt den filen: filens kontrollsumma, hela
filnamnet (utgåvenamnet), eller filmens/avsnittets IMDb-id från bibliotekets `.nfo`-filer
(som Emby, Jellyfin och Kodi skriver) följt av en kontroll av att replikernas tider stämmer
med talet i just din fil; högst tre undertexter provas och en förskjuten flyttas på plats.
Titel, säsong eller avsnitt räcker aldrig, och maskin- eller
AI-översatta undertexter tas inte. Filen sparas som `namn.opensub.sv.srt` och ersätter
aldrig AI-undertexten. Nedladdningar räknas mot ditt kontos gräns hos OpenSubtitles.

Hör taligenkänningen samma ord fel i fil efter fil kan du lägga en **ordlista** i
`/config/glossary.json` (i `data/config/`), till exempel
`[{"heard": "snow goat", "write": "snowgo"}]`. Hela ord byts innan något översätts.

Manuell start är standard. Den automatiska skanningen läser bara mappar där något har ändrats och öppnar bara nya filer, så diskarna kan gå ner i viloläge; med webhooks från Radarr, Sonarr eller Emby läggs ny media till direkt. Automatisk skanning och jobbstart kan väljas i
inställningarna. Befintliga SubSynq-undertexter skrivs inte över automatiskt;
borttagning via gränssnittet kräver bekräftelse och sker direkt, utan att vänta i kön.
Knappen "Ta bort AI-undertext" finns på varje fil som har en AI-undertext.

Webhooks från Radarr, Sonarr, Jellyfin och Emby köar bara ett jobb när
**Starta undertextjobb automatiskt** (Inställningar › Allmänt) är på. Är den av
händer ingenting när en fil importeras.

Har filen flera ljudspår (till exempel en dubbning först och originalet efter)
väljer SubSynq själv: ett svenskt spår först (det behöver ingen översättning),
annars ett engelskt. Kommentar- och syntolkningsspår hoppas över, en
språkmärkning kontrolleras mot ljudet och spår utan märkning avlyssnas. Finns
flera spår på samma språk väljs filens standardspår, sedan det med flest kanaler.
Finns varken svenska eller engelska används filens standardspår. Bredvid
**Skapa undertext** finns rutan **Ljudspår** där du kan välja ett
spår själv; det valet används alltid, även vid omförsök och omkörning.

## Modeller och körsätt

Silero VAD hittar talpartier och ingår i programmet. Svenska och norska språkpaket samt tamilmodellen används även på hyrd GPU när respektive språk behövs. Vid moln-GPU skickas även VAD-anropen till molnservern; modellen måste köras med CUDA. Språkmodeller måste vara helt laddade på GPU innan textgenerering. Saknas GPU-stöd stoppas jobbet utan lokal CPU-reserv. Modellerna visas under Inställningar → Modeller.

Whisper large-v3 kartlägger språken och Silero hittar talpartier. Qwen3-ASR och
språkspecialister hjälper till med osäkra avsnitt. MRX kan skilja dialog från musik.
Gemma 4 12B delar på översättning och granskning. TranslateGemma är ett alternativ.
Whisper large-v2 är pausad från början.

**Inställningar → Modeller** visar modellerna efter uppgift. Du kan pausa och
återuppta en modell både i kortvyn och i tabellen. Språkpaket har egna knappar
i samma vy. En paus tar inte bort några modellfiler. Under ett jobb kan du
följa prestanda och se rapporterade avvikelser i ljudet när rapporter finns.

För en inaktiv översättningsmodell som TranslateGemma kan du välja **Ta bort från disken**.
Bekräfta borttagningen i dialogrutan. Modellen hämtas inte igen så länge den är inaktiv,
om du inte själv väljer **Hämta till disken**. Båda åtgärderna bevarar ditt pausval.
Om en aktiv uppgift behöver modellen skyddas den även när den är pausad.
Ett skrivskyddat modellager tillåter inga ändringar av filerna.

**Grundmodellerna laddas ner automatiskt** första gången workern startar (cirka 28 GB:
Whisper och Qwen från Hugging Face, Gemma via Ollama). Det kräver internet och
ledigt utrymme i `data/models`. Undertextjobb väntar tills grundmodellerna och de språk
du har slagit på finns. Modellsidan visar vilka som återstår. Redan nedladdade
modeller laddas inte ner igen.

**Diskutrymme:** grundmodellerna (cirka 28 GB) hämtas alltid. Varje språk du slår på
tar 1–6 GB, alla tolv språken tillsammans cirka 39 GB, och programmets Docker-avbildningar
cirka 10 GB. Med alla språk blir SubSynq alltså **närmare 100 GB**. Lägg `data/` på en
disk med gott om plats.

Vilka modeller som används står i filen `app/models.json`, inte i koden. Vill du
byta eller uppgradera en modell lägger du en egen kopia som `/config/models.json`
(i `data/config/`) och ändrar raden: den nya modellen hämtas då automatiskt. Den
gamla ligger kvar tills du själv tar bort den under **Inställningar → Modeller**;
SubSynq tar aldrig bort något av sig själv. Kvalitetskontrollerna är avstämda mot de
modeller som listas, så kör ett prov efter ett modellbyte.

### Välj språk

**Alla språkpaket är frivilliga.** Under **Inställningar → Modeller** kan du
välja ett språk och hämta paketet. **Pausa** gäller en enda modell.
Väljer du **Ta bort** för ett aktivt språkpaket visas vilka modeller som
berörs. Du kan avbryta, inaktivera och behålla filerna eller bekräfta borttagning. Vilka specialister som används beror på språk, körläge och tillgängligt stöd.
Ett installerat paket innebär inte att det används vid varje körning.

För tyska Whisper hämtar programmet en versionslåst CTranslate2-export och
kontrollerar alla fem filerna innan installationen godkänns. Om en tidigare
hämtning var ofullständig kan du försöka igen från modellsidan.

| Språk | Storlek |
| --- | --- |
| Engelska | 2,5 GB |
| Svenska | 2,9 GB |
| Norska (bokmål och nynorska) | 6,2 GB |
| Danska | 3,1 GB |
| Franska | 3,1 GB |
| Tyska | 3,1 GB |
| Spanska (även mexikansk spanska) | 4,4 GB |
| Ryska | 3,1 GB |
| Japanska | 1,5 GB |
| Hindi | 3,1 GB |
| Tamil | 4,8 GB |
| Kinesiska (mandarin och kantonesiska) | 0,9 GB |

Grundmodellen Whisper large-v3 kan läsa tal även utan ett särskilt språkpaket.

SubSynq kontrollerar också var 12:e timme om det finns en **nyare version** av de
listade modellerna. Det visas under **Inställningar → Modeller** som "ny version finns",
med en uppdateringsknapp: först när du trycker på den hämtas den nya versionen och den
gamla tas bort. Inget uppdateras av sig självt, och uppdateringen väntar tills inget
undertextjobb körs.

**Hårdvara:**

- **CPU** fungerar och är verifierad i avgränsade prov, men lång film tar lång tid.
- **NVIDIA-GPU** är målet för snabb körning, med minst 16 GB VRAM. Bilderna är
  byggda för CUDA 12.8, så värden behöver en NVIDIA-drivrutin som stöder det.
  Stödet är ännu **inte verifierat på en Unraid-värd**.
- **AMD-GPU stöds inte ännu.** Det behöver byggas separat för Linux/Unraid.
  Tidigare försök via Windows (WSL) fungerade dåligt och ingår inte.

Välj inte hårdvara enbart efter att den syns i en lista. Gemma kan kräva mycket
minne på värden, så kontrollera ledigt RAM före körning.

**Molnläget är fortfarande under utveckling.** Molnjobb kostar pengar (per timme
och per hämtad GB) och skickar ljud och dialogtext till den hyrda servern. Läs
[CLOUD-GPU.md](CLOUD-GPU.md) före användning.

Välj **Starta molnsession** och godkänn villkoren för hyran. Jobb med
moln-GPU som uttryckligt krav väntar tills sessionen är redo. Flera jobb kan
dela server. Välj **Stoppa molnsession** när du är klar. Ett pågående jobb
får avslutas först. Kontrollera hos leverantören att hyran verkligen upphört.

## Lagring

| Sökväg i containern | Innehåll |
| --- | --- |
| `/config` | Databas, inställningar, sparad källtext och kvalitetsrapporter |
| `/models` | Modellfiler och cache |
| `/movies` | Filmbibliotek |
| `/tv` | Seriebibliotek |
| `/extra` | Klipp och övriga videofiler |

Mediamapparna kan ligga på egna diskar eller shares. Webbappen läser media och
kan, bara när du själv väljer det under **Städa undertexter**, flytta `.srt`-filer
till en papperskorg i `/config/trash` (inget raderas direkt och videofiler rörs
aldrig); containerns användare (`SUBSYNQ_UID`/`SUBSYNQ_GID`) behöver därför
skrivrätt i mediamapparna. Workern har skrivåtkomst för undertextfiler. Svensk undertext får namnet
`Film.ai.sv.srt`, och en vald engelsk extrafil får `Film.ai.en.srt`.

Modeller, media, undertexter, databas och lokala `.env`-filer ingår inte i
Git-arkivet. Webbgränssnittet saknar inloggning och är avsett för ett lokalt
nätverk. Hälsokontrollen `/health` visar serverstatus, inte undertextkvalitet.

## Dokumentation

| Dokument | Innehåll |
| --- | --- |
| [CHANGELOG.md](CHANGELOG.md) | Versionshistorik |
| [CLOUD-GPU.md](CLOUD-GPU.md) | Molnkörning, kostnader och kvarstående begränsningar |
| [Modellprov](ai/README-ASR-PROBES.md) | Separata diagnostikverktyg |

Versionsnotiser beskriver ändrat beteende och begränsningar utan privata testkörningar.

Mappen [tests/](tests/README.md) hör till källkoden och används före publicering.
Den ingår inte i Docker-imagerna. Egna jobb, media, modeller och konfiguration
följer inte med en ny installation.

## Licens

SubSynqs egen kod är fri att använda, ändra och dela enligt [MIT-licensen](LICENSE).

AI-modellerna som SubSynq hämtar ingår **inte** i den licensen. De ägs av sina upphovsmakare och har egna villkor
(bland annat Whisper under MIT, Qwen3-ASR under Apache-2.0 och Gemma under Googles egna Gemma-villkor). Läs dem innan du
använder modellerna på annat sätt än för eget bruk.

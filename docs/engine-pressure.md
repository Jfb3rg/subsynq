# Minnesmätning i den lokala översättningsmotorn · valfritt tillägg i 0.8.589

Tillägget låter workern se motorcontainerns egen minnesanvändning. Det är avstängt om `compose.pressure.yaml` utelämnas. Utan tillägget redovisas motorns minne som okänt. Bakgrund finns i [avsnitt 2 i planen](integration-0.8.589.md).

**Provat i isolerad Docker på x86-64.** Den låsta motoravbilden med Ollama 0.40.16 har Perl och `/usr/bin/ollama`. Kontrollerna omfattade syntetiska cgroup-filer, signaler, fel i läsaren och verkliga CPU-anrop med skrivskyddad mätvolym hos läsaren. Se [provrapport](prov-0.8.589.md). Compose-tillägget som komplett installation, Unraids mallflöde och ARM återstår att prova. Kontrollera förutsättningarna före första starten.

## Så fungerar det

`tools/engine-pressure/start.sh` startar insamlaren i bakgrunden och ersätter sedan sig själv med Ollama. Ollama behåller process-id, signaler och slutkod. Om insamlaren inte kan starta skrivs en kort kod i motorns logg och Ollama startar ändå. Insamlaren startas inte om under motorns livstid.

`collector.pl` läser containerns egen cgroup v2 ungefär en gång per sekund. Den använder Perl eftersom Ollamas avbild antas sakna Python. Inga extra paket, underprocesser, nätanrop, portar eller Docker-socket behövs. Insamlarens eget minne ingår i motorns värde.

| Fält i `pressure.json` | Betydelse |
|---|---|
| `version` | Alltid 1 |
| `generation` | Nytt positivt heltal vid varje start av motortjänsten. Ändras inte när Ollama byter modellprocess. |
| `seq` | Ökar för varje försök att skriva ett prov. Luckor kan förekomma efter skrivfel. |
| `at_ms` | `CLOCK_MONOTONIC` i millisekunder, avläst strax före mätvärdena |
| `current`, `limit`, `anon`, `file` | Byte |
| `high`, `max`, `oom`, `oom_kill` | Räknare från `memory.events` |
| `psi` | `some total` från `memory.pressure`, i mikrosekunder |

Alla värden är heltal. Ett värde som inte kan läsas utelämnas. **Obegränsat tak utelämnas också**, så saknad `limit` kan betyda antingen obegränsat eller oläsbart. Saknas `current` tas filen bort tills värdet kan läsas igen. Cgroup v1 ger därför inget prov.

Filen byts atomiskt i en katalog i RAM på högst 64 KiB. Motorns användare skriver, workern monterar katalogen skrivskyddat. Ett lås släpper bara in en skrivare. Insamlaren vägrar starta om katalogen är en länk, ägs av någon annan eller är skrivbar för grupp eller övriga.

**En gammal fil kan ligga kvar** när containern stoppas eller insamlaren dödas. Läsaren måste därför kontrollera provets ålder. Äldre än tre sekunder, eller en tidpunkt i framtiden, är okänt. Processer med samma användare i motorns container kan tekniskt skriva i katalogen. Kanalen skyddar mot workern och andra tjänster, inte mot motorn själv.

## Compose

Använd tillägget enbart när kön är tom och ingen molnsession pågår. Tillägget väljer en låst Ollama-avbild för mätning. Kontrollera att motorversionen är kompatibel med befintliga modeller innan du byter. Kontrollera att Perl, /usr/bin/ollama och cgroup v2 finns i avbilden och på värden. Låt endast betrodda administratörer ändra filerna i `tools/engine-pressure`. Motorn kör dem med sin ordinarie användare.

Kör från projektkatalogen. Behåll båda filerna i senare Compose-kommandon så länge tillägget används.

```sh
docker compose -f compose.yaml -f compose.pressure.yaml config --quiet
docker compose -f compose.yaml -f compose.pressure.yaml up -d --no-deps translate-engine worker
```

Motorn kör som root. Volymens grupp följer `SUBSYNQ_GID` med 1000 som standard. Kontrollera efter några sekunder.

```sh
C="docker compose -f compose.yaml -f compose.pressure.yaml"
$C exec worker cat /run/subsynq-pressure/pressure.json
$C exec worker sh -c 'touch /run/subsynq-pressure/x'   # ska nekas
$C logs --tail 50 translate-engine | grep engine-pressure
```

Upprepa den första raden. `seq` och `at_ms` ska öka och `generation` vara oförändrad.

| Kod i motorns logg | Innebörd |
|---|---|
| `ok` | Prov skrivs |
| `no_perl`, `unsupported_platform` | Avbilden eller plattformen stöds inte |
| `no_directory`, `wrong_owner`, `unsafe_mode`, `not_writable` | Kontrollera volymens ägare och rättigheter |
| `second_writer` | En annan insamlare använder samma volym |
| `cgroup_unavailable`, `write_failed` | Inga nya prov just nu. Nya försök görs varje sekund. |
| `bad_arguments`, `no_engine`, `no_clock` | Insamlaren kunde inte starta |

**Annan användare.** Volymens `uid` ska vara motorns användare och `gid` workerns grupp. Docker ändrar inte alternativen på en befintlig volym. Stoppa tjänsterna och ta bort just den volymen innan nya alternativ används.

**Återgång.** Kör med tom kö samma `up` med enbart `compose.yaml`. Ta sedan bort `subsynq_engine-pressure` med `docker volume rm`. Volymen innehåller bara det senaste provet.

## Valfri inkoppling i Unraid

Gäller en egen installation med separata containrar. Befintliga mallar är oförändrade. Den publika mallen kör motorn som root och workern som `99:100`. Kontrollera de faktiska värdena först.

1. Lägg `start.sh` och `collector.pl` i en egen mapp, till exempel `/path/to/engine-pressure`. Endast en betrodd administratör ska kunna ändra dem, eftersom motorn kör dem.
2. Skapa volymen en gång i Unraids terminal:

   ```sh
   docker volume create --driver local --opt type=tmpfs --opt device=tmpfs \
     --opt o=size=64k,mode=2750,uid=0,gid=100,nosuid,nodev,noexec subsynq-engine-pressure
   ```

3. Notera motorns nuvarande **Repository**, **Extra Parameters** och **Post Arguments**. Lås Repository till den installerade avbildens digest, som visas av `docker image inspect --format '{{json .RepoDigests}}' ollama/ollama:latest`.
4. Lägg till detta i motorns **Extra Parameters** och behåll resten:

   ```text
   --entrypoint /bin/sh --mount type=bind,src=/path/to/engine-pressure,dst=/engine-pressure,readonly --mount type=volume,src=subsynq-engine-pressure,dst=/run/subsynq-pressure,volume-nocopy
   ```

   Sätt **Post Arguments** till `/engine-pressure/start.sh /usr/bin/ollama serve`.
5. Lägg till detta i workerns **Extra Parameters**:

   ```text
   --mount type=volume,src=subsynq-engine-pressure,dst=/run/subsynq-pressure,readonly,volume-nocopy -e SUBSYNQ_PRESSURE_FILE=/run/subsynq-pressure/pressure.json
   ```

6. Tillämpa ändringarna när kön är tom. För återgång, återställ de noterade fälten och ta bort volymen.

Ersätt /path/to/engine-pressure med din absoluta katalog. Använd en egen volym för varje installation.

## Kontrollera vad som gäller i drift

Mallvärden visar inte vad en äldre container kör med. Läs den aktuella containern:

```sh
docker inspect --format '{{.Config.Image}} {{.Config.User}} minne={{.HostConfig.Memory}} cpu={{.HostConfig.NanoCpus}}' CONTAINER
docker exec CONTAINER sh -c 'env | grep -E "^(OLLAMA_(NUM_PARALLEL|MAX_LOADED_MODELS|KEEP_ALIVE)|LLAMA_ARG_CACHE_RAM)="'
docker exec CONTAINER cat /sys/fs/cgroup/memory.max
```

`minne=0` och `memory.max` med värdet `max` betyder att containern saknar eget minnestak. En variabel som saknas styrs av motorversionens standard. Motorns startlogg visar vilka värden den faktiskt använder. En fråga kan dessutom ange egen kvarhållningstid.

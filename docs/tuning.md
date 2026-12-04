# Fase 3: cache e taratura

Il 4 dicembre 2026 il runtime della [Fase 2](runtime.md) è stato esteso con due cache esatte e misurato sulla VAST. I limiti del portatile erano emulati:
- 5,5 GiB di VRAM per l'intero dispositivo;
- letture dal disco senza la cache dei file del sistema operativo;
- una soglia sull'RSS.

Con la configurazione proposta (6 GiB di cache dei pesi in RAM più la cache dei prompt), le **40 immagini del corpus restano identiche bit per bit** al riferimento. Una 512² scende da 21,1 s a 7,5 s, più veloce dell'originale (9,4 s), con un RSS massimo di 8,5 GiB. Le prove sono in [evidence/phase3](evidence/phase3/).

## Il tetto: tutto in RAM

Prima di progettare la cache ho misurato il caso limite. Sulla VAST, con 62 GB di RAM, ho tenuto in RAM tutti i pesi (`--ram-cache-gib 22`). Si vede così cosa resta quando il disco sparisce, cioè calcolo più copie verso la GPU.

| | Fase 2, tutto dal disco | Tutto in RAM |
|---|---:|---:|
| Totale 512² | 21,1 s | 6,7 s |
| Passo DiT 512² | 2,17 s | 0,66 s |
| Totale 1024² | 26,3 s | 23,8 s |
| Passo DiT 1024² | 2,69 s | 2,67 s |
| Text encoder | 2,05 s | 0,62 s |

Le conclusioni:
- **A 512².** Il disco pesa più di due terzi del tempo.
- **A 1024².** Il passo è già limitato dal calcolo anche leggendo tutto dal disco. Lì la cache serve solo al text encoder.

## Memoria pinned della dimensione giusta

Per le copie asincrone verso la GPU la RAM deve essere "pinned", cioè bloccata in memoria fisica. Il primo tentativo usava `torch.empty(..., pin_memory=True)`. L'allocatore pinned di PyTorch però arrotonda ogni richiesta alla potenza di due successiva: un blocco da 362 MiB occupava 513 MiB di RSS, e la cache da 18 GiB del tetto portava l'RSS a 28,7 GiB.

Ora la memoria si alloca diversamente ([`streaming.py`](../zimage_consumer/streaming.py), `PinnedBuffer`):
- una mappatura anonima della dimensione esatta (`mmap`), allineata alla pagina come richiedono le letture senza buffer;
- registrata con `cudaHostRegister`.

PyTorch la riconosce come pinned (`is_pinned()`) e la copia va a 13,1 GB/s, come prima. Lo stesso vale per i due buffer di transito, quindi anche senza cache l'RSS scende da 2,9 a 2,45 GiB.

Registrare costa circa 0,8 s per GiB. Le pagine grandi del kernel (transparent huge pages) non cambiano nulla: il costo è nel driver. Lo si paga una volta per processo, la prima volta che ogni blocco viene letto. Per questo la prima immagine di un processo con 6 GiB di cache impiega circa 31 s invece di 26.

## Cache dei pesi in RAM, con un pianificatore adattivo

La cache tiene in RAM pinned i byte esatti di alcune unità: blocchi del DiT, strati del text encoder, refiner, decoder del VAE. Ogni unità scelta viene letta dal disco direttamente nel suo buffer la prima volta che serve; dopo, la copia verso la GPU parte dalla RAM. I byte sono gli stessi del file, quindi la cache non tocca l'equivalenza.

Quali unità tenere dipende dalla risoluzione:
- un blocco del DiT in cache evita 8 letture per immagine, ma fa guadagnare tempo solo se il passo è limitato dal disco, cioè a 512² e non a 1024²;
- uno strato del text encoder evita una lettura per ogni prompt nuovo, e il text encoder è sempre limitato dal disco.

Il pianificatore ([`runtime.py`](../zimage_consumer/runtime.py), `_plan_cache`) funziona così.
1. **Misure.** Al passo 1 di ogni immagine cronometra un blocco residente in VRAM con eventi CUDA: è calcolo puro, senza trasferimenti. Misura anche la banda reale del disco.
2. **Blocchi del DiT necessari.** Da queste misure calcola quanti blocchi servono in RAM perché la lettura degli altri stia sotto il calcolo di un passo:
   - circa 17 blocchi (6 GiB) a 512²;
   - 1 blocco a 1024².

   Il numero non scende mai durante il processo, così la cache non oscilla tra risoluzioni.
3. **Riempimento.** Prima i blocchi necessari, poi le unità lette una volta per immagine, poi gli strati del text encoder, infine gli altri blocchi del DiT.
4. **Quali blocchi.** I blocchi residenti in VRAM e quelli in cache seguono un ordine fisso a "inversione di bit". I residenti sono i primi dell'ordine, quelli in cache gli ultimi, e i pochi letti dal disco restano distribuiti lungo la rete: le loro letture si sovrappongono al calcolo degli altri.

La politica fissa "prima il DiT" resta disponibile come `--cache-policy dit-first`.

## Cache dei prompt

Il text encoder dipende solo dai token del prompt. Il runtime conserva quindi l'uscita dello strato 34 per ogni coppia (id dei token, maschera): sono 2,6 MB per prompt. La conserva in memoria e, se si vuole, su disco in formato safetensors (`prompt_cache_dir`). La chiave è uno SHA-256 dei token e dell'identità dei pesi del text encoder.

Un prompt già visto, con un altro seed o un'altra risoluzione, salta il text encoder: 0,002 s invece di 2 s. Il tensore restituito è quello calcolato, byte per byte. In questo caso il runtime restituisce solo lo stato che la pipeline usa, quindi il confronto ammette l'assenza degli altri stati nascosti (`--allow-missing 'text.hidden_states.*'`).

## Cosa non è stato fatto, e perché

- **CUDA graphs.** Con tutti i pesi in RAM e una sincronizzazione dopo ogni blocco ([`tools/profile_steps.py`](../tools/profile_steps.py)), un blocco a 1024² impiega 82 ms. In Fase 0 il calcolo puro era 83 ms. Non c'è overhead di Python da togliere, quindi i CUDA graphs non darebbero nulla.
- **Passo 0 più lento.** Il primo passo di ogni immagine dura circa 0,8 s in più (3,5 s contro 2,68 s a 1024²). Succede anche nell'originale: 3,57 s contro 2,81 s su un'immagine successiva alla prima nel processo. Con una sincronizzazione per blocco il passo 0 è uguale agli altri. Non è un costo del runtime: è con ogni probabilità la GPU che riprende le frequenze dopo la pausa tra le fasi.
- **`empty_cache` tra le fasi.** Senza (`--keep-gpu-memory`), i tempi sono gli stessi entro l'1%. Resta attivo perché tiene più basso il picco di VRAM tra le fasi.
- **Sovrapporre il caricamento dei residenti al text encoder.** Le due fasi leggono dallo stesso disco, quindi sovrapporle non accorcia il totale.

## Campagna

Tutte le esecuzioni usano il budget VRAM di 5,5 GiB e letture `O_DIRECT`. Ogni configurazione gira in un processo nuovo.

### Corpus completo con il profilo proposto

Configurazione: cache dei pesi 6 GiB (adattiva), cache dei prompt da 16 voci, soglia RSS di 9 GiB.

**40/40 immagini identiche al riferimento.**

| Risoluzione | Originale `group` | Fase 2 | **Fase 3** | Passo a regime (Fase 3) |
|---|---:|---:|---:|---:|
| 1024² (16) | 25,1 s | 26,3 s | **25,9 s** | 2,68 s |
| 1344×768 (12) | 24,6 s | 25,8 s | **23,4 s** | 2,62 s |
| 512² (12) | 9,4 s | 21,1 s | **7,5 s** | 0,72 s |
| RSS massimo | 37,7 GiB | 2,9 GiB | **8,5 GiB** | |
| Picco VRAM del dispositivo | 4463 MiB | 5269 MiB | **5307 MiB** | |

**Attenzione:** nel corpus ogni prompt compare a più risoluzioni e con più seed, quindi la cache dei prompt colpisce spesso. Le mediane di 1344×768 e 512² comprendono il text encoder saltato. Lo sweep qui sotto usa invece solo prompt diversi.

### Sweep della cache dei pesi: 8 prompt tutti diversi

Il carico misto è composto da 4 immagini a 1024² seguite da 4 a 512². Le mediane escludono la prima immagine del processo.

| Cache | RSS massimo | Totale 8 immagini | 1024²: totale (text encoder) | 512²: totale (passo) |
|---|---:|---:|---:|---:|
| 0 | 2,45 GiB | 189,0 s | 26,1 s (2,05 s) | 21,0 s (2,17 s) |
| 3 GiB | 5,6 GiB | 167,5 s | 25,7 s (1,50 s) | 14,8 s (1,39 s) |
| 6 GiB adattiva | 8,5 GiB | 149,8 s | 25,2 s (0,71 s) | 9,6 s (0,72 s) |
| 6 GiB "prima il DiT" | 8,4 GiB | 146,5 s | 25,9 s (2,05 s) | 9,6 s (0,72 s) |

Tutte le configurazioni danno 8/8 immagini identiche al riferimento.

**Come leggere lo sweep:**
- **Il valore della cache dipende dalla risoluzione.** A 512² 6 GiB di cache valgono 11 s per immagine. A 1024² valgono 1,3 s, cioè il text encoder.
- **Adattiva contro "prima il DiT".**
  - Su un carico solo a 1024² l'adattiva fa risparmiare 1,3 s per prompt nuovo.
  - Al primo passaggio a 512² paga una volta circa 5 s, perché ricarica e registra i blocchi del DiT al posto degli strati del text encoder.
  - Da lì in poi le due politiche coincidono.
  - In questo carico misto "prima il DiT" finisce 3 s prima.
- **La scelta.** Resta l'adattiva come predefinita, perché 1024² è la risoluzione nativa del modello.

### Lettore portabile

La lettura dei file è stata spostata in [`fileio.py`](../zimage_consumer/fileio.py), con due implementazioni:
- Linux: `pread` con `O_DIRECT`;
- Windows: `ReadFile` con `FILE_FLAG_NO_BUFFERING`.

Entrambe sono provate su un file di prova, sia sulla VAST sia sul portatile. Sulla VAST il runtime con il nuovo lettore dà gli stessi bit e gli stessi tempi su tre immagini.

L'harness di misura registra ora il picco del working set su Windows.

## Cosa significa per il portatile

| Risorsa | Portatile | Profilo proposto |
|---|---|---|
| VRAM | 6 GB | picco 5,3 GB (budget 5,5 GiB) |
| RAM | circa 10,7 GiB liberi | RSS 8,5 GiB con 6 GiB di cache; 5,6 GiB con 3 GiB; 2,45 GiB senza cache |

Se la RAM libera è meno di circa 10,5 GiB, conviene una cache più piccola.

Sul portatile i rapporti cambiano, secondo le stime della Fase 0:
- il calcolo è circa la metà;
- il PCIe è Gen4 x4, circa 6,5 GB/s.

A 1024² il passo sarà ancora più limitato dal calcolo. A 512² la cache sposta il limite dal disco al PCIe. Il pianificatore misura calcolo e disco sul posto, quindi si adatta da solo.

## Riprodurre

```bash
tools/phase3_campaign.sh   # corpus completo + sweep, circa 35 minuti sulla VAST
```

Le nuove opzioni di `tools/capture.py` per il runtime consumer:
- `--ram-cache-gib`;
- `--cache-policy adaptive|dit-first`;
- `--prompt-cache-entries`;
- `--prompt-cache-dir`;
- `--keep-gpu-memory`;
- `--max-rss-gib`, che fa fallire l'esecuzione se l'RSS supera la soglia.

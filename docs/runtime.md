# Fase 2: runtime esatto con pesi in streaming

Il 4 dicembre 2026, sulla VAST (RTX 3060 da 12 GB), il runtime consumer ha riprodotto bit per bit tutte le 40 immagini del corpus di riferimento della [Fase 1](riferimenti.md). Il limite di VRAM era quello del portatile: 5,5 GiB per l'intero dispositivo. Manifest, riepilogo e confronto sono in [evidence/phase2](evidence/phase2/).

## Come funziona

Il codice di calcolo è quello di diffusers e transformers, senza modifiche: `ZImagePipeline`, `ZImageTransformer2DModel`, `Qwen3Model`, `AutoencoderKL`. Cambia solo **dove stanno i pesi**. Il runtime è in [`zimage_consumer/`](../zimage_consumer/).

- **Moduli vuoti.** I modelli vengono costruiti con i parametri su `meta`, quindi senza occupare RAM. I pesi non vengono mai caricati interi.
- **Unità.** Un'unità è un blocco del DiT, uno strato di Qwen3 o il decoder del VAE. Per ogni unità il runtime conosce la posizione dei suoi byte nei file safetensors ([`weights.py`](../zimage_consumer/weights.py)).
- **Percorso dei byte** ([`streaming.py`](../zimage_consumer/streaming.py)): file → lettura `O_DIRECT` in un buffer pinned → copia su uno stream CUDA dedicato → slot in VRAM.
  - I byte del checkpoint sono copiati tali e quali, senza conversioni.
  - Un thread legge le unità nell'ordine in cui verranno eseguite. Gli eventi CUDA impediscono di sovrascrivere uno slot ancora in uso o un buffer pinned non ancora copiato.
  - Ogni tensore parte da un indirizzo allineato a 256 byte. Così le euristiche di cuBLAS vedono lo stesso allineamento dell'originale.
- **Hook.** Un pre-hook lega i parametri del modulo come viste sullo slot; il post-hook li slega e restituisce lo slot.
- **Fasi sequenziali.** In VRAM c'è una fase alla volta: text encoder, poi DiT, poi decoder VAE. Alla fine di ogni fase la memoria viene restituita.
- **DiT.**
  - In VRAM restano sempre i pesi non a blocchi (embedder, adaLN, strato finale; circa 0,1 GB).
  - Restano residenti tanti blocchi quanti ne entrano nel budget, cioè 9 a 1024² e 10 a 512². Il budget tiene conto di 3 slot di streaming e di una riserva per le attivazioni proporzionale ai token.
  - I blocchi residenti sono distribuiti lungo la rete, così le letture degli altri si sovrappongono al loro calcolo.
  - Gli altri blocchi passano negli slot a ogni passo.

### Risparmi esatti

Queste ottimizzazioni non cambiano nessun bit dell'uscita:

| Ottimizzazione | Perché è esatta |
|---|---|
| Lo strato 35 di Qwen3 e la norma finale non vengono calcolati | La pipeline usa `hidden_states[-2]`, cioè l'uscita dello strato 34. Il runtime restituisce gli stessi stati, con l'ultimo assente. |
| L'embedding dei token (778 MB) non viene caricato | Si leggono dal file solo le righe dei token del prompt. |
| Il context refiner gira solo al primo passo | La sua uscita dipende solo dalla caption. Dal secondo passo viene riutilizzata, ma solo se gli ingressi sono uguali bit per bit a quelli salvati (14 riutilizzi per immagine). |
| L'encoder del VAE non viene caricato | La generazione da testo usa solo il decoder. |

## Equivalenza

[`tools/compare_runs.py`](../tools/compare_runs.py) confronta ogni immagine con il riferimento: 110 tensori, SHA-256 e PNG.

**Risultato: 40/40 immagini identiche.** Per ogni immagine sono uguali 109 tensori su 109, e il PNG è identico. Le immagini coprono tutto il corpus:
- 12 prompt;
- 3 risoluzioni (1024², 1344×768, 512²);
- 4 seed aggiuntivi.

L'unico tensore assente è `text.hidden_states.36`, cioè lo strato che non viene calcolato. Le 40 immagini sono state generate in un solo processo, quindi l'equivalenza vale anche per le immagini successive alla prima.

## Consumi, a confronto con l'originale

Le misure sono prese sulla VAST, con un budget VRAM di 5,5 GiB e letture `O_DIRECT`, quindi senza la cache dei file del sistema operativo. Si riportano le mediane del corpus e, per la memoria, il massimo.

| | Originale `group` | Originale `sequential` | **Consumer** |
|---|---:|---:|---:|
| RSS di picco del processo | 37,7 GiB | 20,8 GiB | **2,9 GiB** |
| Picco di VRAM del dispositivo (nvidia-smi) | 4463 MiB | 1953 MiB | **5269 MiB** |
| Picco di VRAM, fase text encoder | 1385 MiB | 893 MiB | 965 MiB |
| VRAM riservata da PyTorch | 4,14 GiB | 2,51 GiB | 4,98 GiB |
| Totale a 1024² | 25,1 s | 43,4 s | **26,3 s** |
| Passo DiT a regime, 1024² | 2,80 s | – | **2,69 s** |
| Totale a 1344×768 | 24,6 s | – | 25,8 s |
| Totale a 512² | 9,4 s | – | 21,1 s |
| Text encoder | 1,28 s | – | 2,05 s |
| Decode VAE, 1024² | 0,64 s | – | 0,85 s |

Per `group` e `sequential` i valori di memoria e il totale di `sequential` vengono dall'immagine `hanfu`; i tempi di `group` sono le mediane del corpus di riferimento.

**Limiti del portatile.**
- **VRAM:** il picco di 5269 MiB sta sotto i 6 GB. L'allocatore di PyTorch è limitato a 5135 MiB e il contesto CUDA occupa 112 MiB.
- **RAM:** 2,9 GiB contro circa 11 GB liberi. Restano quindi 8 GB per una cache dei pesi in RAM.

## Dove va il tempo

Per ogni immagine il runtime legge dal disco circa 78 GB:
- i 23 blocchi non residenti del DiT, per 8 passi;
- il text encoder;
- il decoder del VAE.

Alla velocità misurata in Fase 0 (3,47 GB/s), il calcolo aspetta i pesi per circa 15,5 s dei 22,5 s di denoise.

- **A 1024².** Leggere un passo richiede circa 2,4 s, poco meno del calcolo (2,66 s). Lo streaming quasi non costa nulla: il passo è più veloce dell'originale con offload.
- **A 512².** Il calcolo è 4 volte più breve (0,66 s), quindi il passo è limitato dal disco: 2,17 s contro 0,98 s dell'originale. L'originale teneva tutti i pesi in RAM, con 37,7 GiB di RSS.
- **Text encoder.** Vale lo stesso: 7 GB letti a ogni prompt.

Sul portatile la velocità dell'SSD determinerà quanto conta questo limite.

## Cosa resta per la Fase 3

- **Cache dei pesi in RAM.** L'opzione `--ram-cache-gib` esiste già, ma non è ancora misurata. Una cache di circa 6–8 GB toglierebbe dal disco gran parte dei blocchi a ogni passo, a costo zero sull'equivalenza.
- **Cache dei prompt.** Gli embedding si possono riusare quando il prompt è identico.
- **Altre ottimizzazioni:** numero di slot, ordine dei residenti, CUDA graphs.
- **Campagna di misure** con l'RSS come soglia.
- **Prova sul portatile.** Sul portatile la GPU ha 30 SM invece di 28, quindi l'equivalenza va ricontrollata contro un riferimento locale.

## Riprodurre

```bash
.venv/bin/python tools/capture.py models/Z-Image-Turbo benchmarks/corpus.json runs/consumer-corpus --runtime consumer
.venv/bin/python tools/compare_runs.py runs/reference-group runs/consumer-corpus
.venv/bin/python tools/summarize.py runs/consumer-corpus
```

Le opzioni del runtime sono:
- `--vram-budget-gib` (predefinito 5,5);
- `--io direct|buffered`;
- `--ram-cache-gib`;
- `--slots`;
- `--resident`.

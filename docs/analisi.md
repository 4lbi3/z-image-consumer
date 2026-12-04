# Z-Image-Turbo su RTX 3060 Laptop 6 GB: analisi delle allocazioni e piano

Stato: analisi iniziale del 4 dicembre 2026. I pesi e le configurazioni vengono dagli header safetensors e dai file di config del repository Hugging Face `Tongyi-MAI/Z-Image-Turbo` alla revisione `f332072aa78be7aecdf3ee76d5c247082da564a6`. Il codice esaminato è quello di diffusers `main` (`ZImagePipeline`, `ZImageTransformer2DModel`). Le sezioni sulle allocazioni contengono le stime iniziali. Le misure reali della Fase 0 sono nella sezione seguente e prevalgono sulle stime.

## Misure della Fase 0 (VAST, RTX 3060 12 GB)

La Fase 0 è stata eseguita il 4 dicembre 2026 sulla VAST.

**Macchina VAST**
- RTX 3060 12 GB: sm_86, 28 SM, PCIe Gen3 x16.
- Threadripper 1920X, 62 GB di RAM, Ubuntu 22.04.

**Software**
- Python 3.12, torch 2.15.0+cu132, diffusers 0.43.0, transformers 5.26.0, tokenizers 0.23.3, safetensors 0.8.0.
- Le versioni esatte sono in `uv.lock`.

I dati grezzi sono in [evidence/phase0](evidence/phase0/).

**Pesi**
- Tutti i file sono stati verificati con lo SHA-256 pubblicato dall'Hub.
- Il DiT è stato convertito in bf16 uno shard alla volta, con `Tensor.to(torch.bfloat16)` sulla CPU.
- Sono 521 tensori. Per ciascuno, `CONVERSION.json` registra l'hash dei byte fp32 e bf16.
- Gli shard convertiti occupano 12,31 GB e lo snapshot completo 20 GB.

**Controlli sul codice delle versioni fissate**

| Punto | Esito |
|---|---|
| Conversione dei pesi | Il caricamento di diffusers converte con `param.to(dtype)`. `ZImageTransformer2DModel` non ha `_keep_in_fp32_modules`, quindi tutto il DiT è bf16. |
| Text encoder Qwen3 | In transformers 5.26, `hidden_states[-2]` è l'uscita del layer di indice 34. Il layer 35 e la norm finale vengono calcolati ma non usati. |

**Hardware**

| Misura | Valore |
|---|---:|
| GEMM bf16, forme del DiT a 4224 token (1024²) | 26,3–26,5 TFLOPS |
| GEMM bf16, forme del DiT a 1088 token (512²) | 24,1–24,8 TFLOPS |
| SDPA a 4224 token: flash / cuDNN / mem-efficient / math | 10,9 / 11,0 / 16,6 / 85,8 ms |
| H2D da memoria pinned / da memoria paginabile | 13,2 / 8,6 GB/s |
| H2D pinned su uno stream separato mentre la GPU esegue GEMM | 12,9 GB/s, con il calcolo rallentato del 3% |
| Lettura dall'SSD con `O_DIRECT` | 3,47 GB/s |

**Modello reale**

| Misura | 1024² (4224 token) | 512² (1152 token) |
|---|---:|---:|
| Blocco DiT originale di diffusers | 83,2 ms | 20,7 ms |
| Passo stimato (32 blocchi) | **2,66 s** | **0,66 s** |
| Picco di attivazioni per blocco | 423 MiB | 115 MiB |
| Decode VAE bf16 | 0,62 s | 0,15 s |
| Picco di attivazioni del decode VAE | **2434 MiB** | 610 MiB |

- Un blocco DiT occupa 348 MiB di pesi.
- Il decoder del VAE ha 49,6 M parametri; il VAE completo ne ha 83,8 M.
- A 1536² il decode VAE arriva a 5474 MiB di picco: **sul portatile serve una soluzione per le risoluzioni oltre 1024²**.

**Conseguenze per il planner**

Spostare a ogni passo i blocchi non residenti costa:

| Risoluzione e sorgente | Banda necessaria |
|---|---:|
| 1024², dall'SSD (8,3 GB in 2,66 s) | 3,1 GB/s, al limite dell'SSD |
| 512², dalla RAM pinned (7,6 GB in 0,66 s) | 11,5 GB/s |

- **1024²:** lo streaming completo dall'SSD è al limite. Una cache in RAM di qualche GB elimina il problema.
- **512²:** il limite è il PCIe anche sulla VAST. Sul portatile (Gen4 x4, da misurare) il passo sarà limitato dal trasferimento, circa 1,2 s.

Banda PCIe, SSD e TFLOPS del portatile restano da misurare con `tools/bench_hw.py`.

## Macchina di destinazione

| Risorsa | Valore | Nota |
|---|---|---|
| GPU | RTX 3060 Laptop, 6144 MiB, sm_86, driver 595.79 | circa 200 MiB già occupati a riposo |
| Link PCIe | la GPU supporta Gen4 x16, a riposo risulta Gen1 x4 | l'i7-11370H (Tiger Lake H35) ha 4 linee PCIe 4.0 dalla CPU: probabile **Gen4 x4, circa 6,5 GB/s reali**. Da misurare sotto carico |
| RAM | 23,7 GiB totali, circa 10,7 GiB liberi | WSL2 vede solo circa 9 GiB |
| SSD | C: Crucial P5 1 TB (107 GB liberi), D: SK hynix PC711 512 GB | lettura sequenziale stimata 3 GB/s circa |
| CPU | i7-11370H, 4 core e 8 thread | |

## Componenti del modello

| Componente | Classe | Parametri | Sul disco | In memoria (riferimento bf16) |
|---|---|---:|---|---:|
| Text encoder | Qwen3-4B (`Qwen3Model`), 36 layer, hidden 2560 | 4,023 B | **BF16**, 7,67 GiB | 8,05 GB |
| Transformer (DiT) | S3-DiT a flusso singolo, dim 3840, 30 layer + 2 noise refiner + 2 context refiner | 6,154 B | **FP32**, 22,9 GiB | 12,31 GB |
| VAE | AutoencoderKL di FLUX, 16 canali latenti | 84 M (decoder circa 50 M) | BF16, 160 MiB | 0,17 GB (decoder circa 0,1 GB) |

Il DiT è pubblicato in FP32. Il README ufficiale lo carica con `torch_dtype=torch.bfloat16`, cioè con un cast fp32→bf16 al caricamento. Una conversione fatta una volta sola con la stessa operazione `.to(torch.bfloat16)` produce gli stessi bit, e si verifica confrontando gli hash.

### Granularità utile per lo streaming

| Unità | Parametri | bf16 |
|---|---:|---:|
| Blocco DiT con modulazione (30 `layers` + 2 `noise_refiner`) | 180,9 M | 361,8 MB |
| Blocco `context_refiner` (senza adaLN) | 176,9 M | 353,9 MB |
| Layer Qwen3 | 100,9 M | 201,8 MB |
| Embedding Qwen3 (151936 × 2560) | 389 M | 778 MB |

## Cosa fa l'originale, passo per passo

1. **Prompt.** Si applica il chat template di Qwen3 con `enable_thinking=True`, il **padding fisso a 512 token** e la maschera di attenzione. L'encoder restituisce `hidden_states[-2]`, cioè l'uscita del penultimo layer. Si tengono solo i token validi.
2. **Rumore iniziale.** `randn` in fp32 con forma `[1, 16, H/8, W/8]` su un generatore CUDA.
3. **Scheduler.** `FlowMatchEulerDiscreteScheduler` con shift 3,0. `num_inference_steps=9` produce 8 passaggi del DiT. Il Turbo usa `guidance_scale=0`, quindi niente CFG e batch 1.
4. **DiT a ogni passo.** Embedding dei patch 2×2, poi 2 `noise_refiner` sui token immagine (modulati dal timestep). Seguono 2 `context_refiner` sui token di testo, **che non dipendono dal timestep**. Infine 30 layer sulla sequenza unificata, testo più immagine, e il final layer. Con batch 1 la maschera è `None`, quindi SDPA può usare il kernel flash.
5. **VAE.** `latents / 0.3611 + 0.1159`, poi il decode in bf16. `force_upcast` non è usato da questa pipeline.

## Cosa serve all'originale "as is"

- `pipe.to("cuda")` richiede circa 20,5 GB di pesi residenti più le attivazioni, quindi in pratica una GPU da 24 GB.
- Con `low_cpu_mem_usage=False`, come nel README, il DiT viene materializzato in FP32 in RAM (24,6 GB) prima del cast. Il picco di RAM al caricamento è quindi superiore a 25 GB: per la macchina VAST di riferimento servono almeno 48 GB di RAM.
- `enable_model_cpu_offload()` porta comunque l'intero DiT in VRAM, circa 12,3 GB più le attivazioni.

## Allocazioni stimate per fase sulla 3060 Laptop

### Attivazioni DiT

A 1024² ci sono 4096 token immagine più la didascalia arrotondata a multipli di 32: circa 4200 token in totale.

| Tensore | Dimensione a 1024² |
|---|---:|
| Stato nascosto (4200 × 3840, bf16) | 32 MB |
| Uscite intermedie della FFN, w1 e w3 (4200 × 10240) | 86 MB ciascuna |
| Copie fp32 per la RoPE di q e k | circa 65 MB ciascuna, transitorie |
| **Picco transitorio per blocco** | **circa 0,5–0,6 GB** |

A 512² (circa 1100 token) il picco scende a circa 0,15 GB.

### Budget VRAM nella fase DiT

| Voce | 1024² | 512² |
|---|---:|---:|
| Utilizzabile da PyTorch (6144 meno 200 di altri processi meno circa 350 di contesto CUDA) | circa 5,4 GB | circa 5,4 GB |
| Attivazioni | 0,6 GB | 0,15 GB |
| Slot di prefetch (3 × 362 MB) | 1,1 GB | 1,1 GB |
| Margine | 0,3 GB | 0,3 GB |
| **Blocchi residenti** | **circa 9 (3,3 GB)** | **circa 11 (4,0 GB)** |
| Da spostare a ogni passo | 23 blocchi, 8,3 GB | 21 blocchi, 7,6 GB |

### Tempo per passo

Il tempo per passo è circa il massimo tra calcolo, trasferimento PCIe dei blocchi non residenti e lettura dall'SSD della parte non tenuta in RAM. Le tre attività si sovrappongono se il prefetch è asincrono.

| Ipotesi (da misurare) | 1024² | 512² |
|---|---:|---:|
| Calcolo (circa 59 TFLOP contro circa 13 TFLOP, a circa 13–14 TFLOPS bf16 effettivi) | **circa 4,3 s** | circa 1,0 s |
| PCIe Gen4 x4 a 6,5 GB/s | 1,3 s | 1,2 s |
| Tutto dall'SSD a 3 GB/s, senza cache in RAM | 2,8 s | 2,5 s |
| Con 5 GB di cache pinned in RAM | 1,1 s dall'SSD | 0,9 s dall'SSD |

Conseguenza principale: **a 1024² il limite è il calcolo della GPU, anche leggendo ogni passo dall'SSD con una RAM di processo di circa 2–3 GB.** A 512² il limite è l'I/O. Lì una cache in RAM configurabile fa la differenza, oppure la cache standby di Windows con letture bufferizzate, che non pesa sulla RSS del processo.

Stima per un'immagine a 1024²: circa 35 s per gli 8 passi, più 2–3 s di text encoder a freddo, più 2–3 s di VAE.

### Text encoder

- Ogni nuovo prompt richiede la lettura di 35 layer, circa 7,06 GB. Il calcolo è minimo: 512 token, circa 4 TFLOP. Il collo di bottiglia è l'I/O: circa 2,4 s dall'SSD.
- La VRAM necessaria è di 2–3 slot da 202 MB più attivazioni trascurabili.

### VAE

Serve solo il decoder, circa 0,1 GB. Il picco delle attivazioni a 1024² è da misurare: stimato tra 1,5 e 2,5 GB, con lo stato a 1024² × 128 canali in bf16 pari a 256 MB per tensore. A 1024² dovrebbe stare in VRAM senza tiling, una volta liberato il DiT.

## Ottimizzazioni

### Profilo esatto (bitwise-safe)

1. **Streaming dei pesi a tre livelli**: VRAM residente, RAM pinned e SSD, con un planner che sceglie la ripartizione in base alla risoluzione e al budget. Le copie avvengono su uno stream CUDA separato, il calcolo resta sullo stream di default come nell'originale.
2. **Conversione una tantum** del DiT da fp32 a bf16 con la stessa operazione dell'originale. Il file è organizzato per blocco e allineato a 4 KiB per le letture non bufferizzate. Non si materializza mai il DiT fp32 in RAM.
3. **Si salta ciò che l'originale calcola ma non usa:**
   - l'ultimo layer di Qwen3 e la norm finale, perché si usa `hidden_states[-2]`;
   - l'encoder del VAE;
   - il mantenimento dei 37 hidden state.
4. **Lookup dell'embedding sulla CPU**: si copiano solo le 512 righe necessarie invece di 778 MB. È una gather, quindi esatta.
5. **Context refiner, embedding della didascalia e RoPE calcolati una volta per immagine** invece che 8 volte. Hanno gli stessi input e un'esecuzione deterministica.
6. **Fasi strettamente sequenziali** (TE, poi DiT, poi VAE) e rilascio immediato della memoria di ciascuna.
7. **Cache su disco dei prompt embedding**: un nuovo seed con lo stesso prompt salta il text encoder.
8. **CUDA graph per blocco su slot statici**, da valutare: riduce l'overhead Python senza cambiare kernel.

### Profili opzionali non esatti, misurati con metriche di qualità rispetto al riferimento

- Togliere il padding del text encoder (512 → L token): cambia la scelta dei kernel GEMM e SDPA.
- Pesi del DiT salvati in FP8 e de-quantizzati in bf16 sulla GPU. Dimezza I/O e RAM. La 3060 non ha tensor core FP8.
- Decode VAE a tile per risoluzioni oltre 1024².
- QKV fuso, `torch.compile`, SageAttention.

## Rischi per l'equivalenza bitwise

Sono gli stessi già incontrati con TRELLIS.2.

| Rischio | Mitigazione |
|---|---|
| **Kernel diversi tra GPU diverse.** cuBLAS sceglie algoritmo e split-K in base ad architettura e numero di SM. Il confronto laptop contro VAST quasi certamente differirà, come in TRELLIS ("diverged at conditioning"). | Un **oracolo locale**: diffusers originale sulla stessa 3060 Laptop, con l'offload a gruppi verso disco di diffusers stesso, che è codice upstream. Il VAST serve come riferimento "as is" e per misurare la distanza tra dispositivi. |
| **RNG.** `randn` su CUDA dipende dalla configurazione di lancio, che a sua volta dipende dal numero di SM: 30 sul laptop, valori diversi su altre GPU. | Nei confronti tra dispositivi si inietta il rumore registrato nel manifest tramite `latents=`. |
| **Backend SDPA.** Su Windows il kernel flash potrebbe mancare e ricadere su mem-efficient. | Il backend va verificato e registrato nel manifest, e deve essere identico nei due rami. |
| **Allineamento dei puntatori e workspace cuBLAS.** | Slot allineati come le allocazioni di PyTorch. GEMM sempre sullo stream di default. |
| **Flag di precisione.** | Lasciare ai default TF32 e `allow_bf16_reduced_precision_reduction`, identici in tutti e due i rami. |
| **Versioni.** La pipeline su diffusers `main` è già cambiata: ci sono `get_default_z_image_sigmas` e la modalità omni. | Versioni fissate di torch, diffusers, transformers e tokenizers, registrate nel manifest. |
| **Comportamento di `hidden_states[-2]`.** Potrebbe cambiare con transformers v5. | Verifica empirica sulla versione fissata. |

Checkpoint da confrontare con forma, dtype e SHA-256, come in `tools/verify_equivalence.py` di trellis2-clean:

- id dei token;
- prompt embedding;
- rumore iniziale;
- uscita del modello e latenti a ogni passo;
- latenti finali;
- tensore decodificato;
- PNG.

## Piano

| Fase | Contenuto | Uscita |
|---|---|---|
| 0. Ambiente e misure | venv `uv` con Python 3.12 e versioni fissate. Download dei pesi originali, circa 32,5 GB su C:. Microbenchmark: banda H2D pinned sotto carico, SSD bufferizzato e non bufferizzato, TFLOPS bf16 sulle forme reali, backend SDPA disponibili, tempo di un blocco DiT, picco del decode VAE. | Le stime di questo documento sostituite da misure |
| 1. Riferimenti | Harness di cattura sui checkpoint. Esecuzione "as is" sul VAST. Oracolo locale con diffusers originale e offload su disco. Corpus fisso di prompt, seed e risoluzioni. | Manifest di riferimento |
| 2. Runtime esatto | Convertitore. Motore di streaming a tre livelli. Text encoder che si ferma al layer 35. DiT con context refiner in cache. Solo decoder VAE. | Equivalenza bitwise con l'oracolo locale, più RSS, VRAM di dispositivo e tempi |
| 3. Tuning | Planner automatico, cache in RAM, CUDA graph, cache dei prompt. Campagna sul corpus intero. | Profilo di base misurato |
| 4. Profili opzionali | FP8, TE senza padding, VAE a tile. | Metriche di qualità rispetto al riferimento |
| 5. CLI e UI | | |

Le differenze rispetto a TRELLIS.2 semplificano il lavoro: niente estensioni compilate (CuMesh, FlexGEMM, o-voxel), una pipeline lineare in tre fasi e meno fonti di non determinismo. La piattaforma principale proposta è quindi **Windows nativo**, che dà tutta la RAM e l'I/O NVMe diretto. Linux sul VAST resta per il riferimento.

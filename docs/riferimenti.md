# Fase 1: riferimenti dell'originale

Il 4 dicembre 2026 il codice originale è stato eseguito sulla VAST, una RTX 3060 da 12 GB con lo stack fissato in `uv.lock`. Ogni tensore intermedio è stato registrato con forma, dtype e SHA-256 tramite [`tools/capture.py`](../tools/capture.py); i confronti si fanno con [`tools/compare.py`](../tools/compare.py). I manifest e il riepilogo sono in [evidence/phase1](evidence/phase1/).

## Definizione dell'originale

- **Codice.** Si usa `ZImagePipeline` di diffusers 0.43.0, senza modifiche, con il DiT in bf16 e il generatore `torch.Generator("cuda").manual_seed(seed)`.
- **Parametri.** `guidance_scale=0`, `num_inference_steps=8`, chiamata identica a quella della model card.
- **Pesi.** Lo snapshot è convertito in bf16, verificato in Fase 0 e identico a ciò che diffusers ottiene convertendo l'fp32 al caricamento.

**Perché 8 passi e non 9 come scrive la model card.** La model card è stata scritta con diffusers 0.36. In quella versione la pipeline imponeva `scheduler.sigma_min = 0`, e con `num_inference_steps=9` ne risultavano 8 aggiornamenti reali più un nono passaggio del DiT a sigma 0, che non cambiava nulla. Il 29 maggio 2026 diffusers ha corretto il comportamento ([huggingface/diffusers#13730](https://github.com/huggingface/diffusers/pull/13730)): ora gli stessi 8 sigma (1, 0,875, …, 0,125, poi lo shift 3) si chiedono con `num_inference_steps=8`. È lo stesso schema del codice nativo degli autori (`Tongyi-MAI/Z-Image`, `inference.py`, 8 passi).

> **Attenzione:** con diffusers 0.43, lo snippet della model card (con 9) produce 9 aggiornamenti reali con sigma diversi, quindi immagini diverse da quelle di riferimento.

**Cosa viene registrato, 110 tensori per immagine:**
- id dei token e maschera;
- i 37 hidden state di Qwen3;
- prompt embedding;
- rumore iniziale fp32;
- per ognuno degli 8 passi: timestep, ingresso e uscita del DiT, latenti dopo lo step dello scheduler;
- le uscite dei 34 blocchi del DiT al passo 0;
- ingresso e uscita del decode VAE;
- l'immagine RGB a 8 bit, più lo SHA-256 del PNG.

## Il posizionamento dei pesi non cambia i calcoli

Il DiT bf16 (12,3 GB) non entra in 12 GB di VRAM, quindi l'originale gira con gli offload di diffusers stesso. Sono state confrontate quattro modalità sulla stessa immagine (`hanfu`, 1024², seed 42):

| Modalità | Pesi | Tensori uguali | PNG |
|---|---|---:|---|
| `group`, seconda esecuzione in un nuovo processo | blocchi del DiT, text encoder e VAE spostati a gruppi su uno stream dedicato | 110/110 | uguale |
| `hybrid` | text encoder e VAE **interamente in VRAM**, come l'originale "as is"; DiT a blocchi | 110/110 | uguale |
| `sequential` | `enable_sequential_cpu_offload`, modulo per modulo con accelerate | 110/110 | uguale |
| `group`, come seconda immagine nello stesso processo | come sopra | 110/110 | uguale |

Ne seguono tre conclusioni:
1. Sulla stessa GPU l'originale è ripetibile bit per bit.
2. Il risultato non dipende da dove stanno i pesi né dall'ordine delle immagini nel processo.
3. Lo streaming dei pesi può quindi, in principio, essere esatto.

`hybrid` è la prova più diretta per il text encoder e per il VAE: eseguiti interamente in VRAM, come nell'originale, danno gli stessi bit che con l'offload.

## Corpus di riferimento

Il corpus è definito in [`benchmarks/corpus.json`](../benchmarks/corpus.json):
- 12 prompt: foto, illustrazione, testo in inglese e in cinese, prompt corti e lunghi;
- 3 risoluzioni: 1024², 512², 1344×768;
- seed 42, più 4 seed aggiuntivi a 1024².

Sono 40 immagini, eseguite in un solo processo con la modalità `group`. Tutte sono completate e sono le firme di riferimento per la Fase 2. Il riepilogo per immagine è in [summary.json](evidence/phase1/summary.json).

| Risoluzione | Immagini | Totale (mediana) | Text encoder | Passo DiT a regime | Decode VAE |
|---|---:|---:|---:|---:|---:|
| 1024×1024 | 16 | 25,1 s | 1,28 s | 2,80 s | 0,64 s |
| 1344×768 | 12 | 24,6 s | 1,29 s | 2,75 s | 0,63 s |
| 512×512 | 12 | 9,4 s | 1,28 s | 0,98 s | 0,16 s |

A 512² il passo dell'originale con offload (0,98 s) è più lento del calcolo puro (0,66 s misurato in Fase 0): il trasferimento dei pesi limita già sulla VAST, con PCIe Gen3 x16.

## Consumi di memoria dell'originale

Le misure vengono dall'immagine `hanfu` 1024² eseguita come prima del processo.

| | Modalità | `group` | `hybrid` | `sequential` |
|---|---|---:|---:|---:|
| RAM | RSS di picco del processo | 37,7 GiB | 29,7 GiB | 20,8 GiB |
| VRAM | PyTorch, riservata | 4,14 GiB | 11,1 GiB | 2,51 GiB |
| VRAM | Picco di dispositivo, fase text encoder | 1385 MiB | 8311 MiB | 893 MiB |
| VRAM | Picco di dispositivo, fase DiT | 2103 MiB | 10015 MiB | 751 MiB |
| VRAM | Picco di dispositivo, fase VAE | 4463 MiB | 11575 MiB | 1953 MiB |
| Tempo | Totale | 28,7 s | 25,7 s | 43,4 s |

**Come leggere i numeri:**
- **VRAM.** Il picco di dispositivo è misurato con nvidia-smi ogni 100 ms. Sulle immagini successive alla prima dello stesso processo resta a 4687 MiB, perché l'allocatore di PyTorch trattiene la memoria riservata.
- **RAM.** L'RSS di `group` comprende le copie pinned in RAM di tutti i pesi, circa 20 GB.
- **Durante il corpus.** Il processo di riferimento occupava 29,3 GiB di RSS, di cui 27,7 GB di memoria condivisa pinned, e 4687 MiB di VRAM.

**L'obiettivo da battere.** Nessuna delle tre modalità rientra nei limiti del portatile, cioè 6 GB di VRAM e circa 11 GB di RAM libera.
- `sequential` sta nella VRAM ma usa 20,8 GiB di RAM ed è lenta.
- `group` è veloce ma usa 37,7 GiB di RAM.

## Spazio su disco

| Voce | Spazio |
|---|---:|
| Ambiente Python (`.venv`) | 5,5 GB |
| di cui librerie NVIDIA | 3,0 GB |
| di cui torch | 1,2 GB |
| di cui triton | 1,0 GB |
| Modelli: DiT bf16 | 12 GB |
| Modelli: text encoder bf16 | 7,5 GB |
| Modelli: VAE | 160 MB |
| Modelli: tokenizer | 16 MB |
| Modelli, totale | **20 GB** (l'originale scaricato sarebbe 32,5 GB, con il DiT in fp32) |
| Esecuzioni di riferimento (`runs/`) | 1,2 GB, quasi tutto dai tensori completi salvati per il pilota |
| **Totale installazione** | **circa 26,7 GB** |

Sul disco della VAST restano 27 GB liberi su 100.

## Cosa serve alla Fase 2

- **Confronto.** Il runtime consumer deve riprodurre gli stessi 110 tensori su questa GPU. Il confronto è `compare.py` contro il manifest di riferimento della stessa immagine; le uscite dei 34 blocchi al passo 0 permettono di localizzare la prima divergenza.
- **Limiti del portatile da emulare sulla VAST.**
  - VRAM: limite all'allocatore di PyTorch, più il picco di dispositivo misurato.
  - RAM: soglia sull'RSS, come `--max-rss-gib` in trellis2-clean.
- **Confronto con il portatile.** Va rifatto, perché le GPU sono diverse: 30 SM contro 28. Sul portatile un riferimento locale si ottiene con la modalità `sequential`, che però richiede circa 21 GiB di RAM e quindi non è eseguibile con circa 11 GB liberi. Per il confronto tra dispositivi si inietta il rumore registrato.

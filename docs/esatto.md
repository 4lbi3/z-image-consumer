# Modalità esatta: bit per bit sotto ogni budget

La modalità esatta deve dare l'immagine dell'originale bit per bit con qualsiasi budget di VRAM e di RAM, a qualsiasi risoluzione. Quando il budget è stretto si accetta un tempo più lungo.

Fino alla Fase 4 restava un buco: la decode VAE. Con un budget di VRAM stretto non era esatta:
- a 1536², 65 dB invece dell'identità;
- a 2048², a tile.

Prove ed esecuzioni sono del 4 dicembre 2026, sulla VAST (RTX 3060 12 GB, budget emulato con il limite dell'allocatore). Manifest, log dei confronti e tabella per immagine sono in [evidence/esatto](evidence/esatto/).

**In sintesi:**
- Con `--vae-tiling exact` la decode è a pieno formato, identica all'originale con qualsiasi budget di VRAM. Le misure di questa pagina sono del pool; la decode pianificata che lo ha sostituito è in [decode.md](decode.md).
- Quello che non entra in VRAM va in RAM *pinned* mappata nello spazio della GPU. Il prezzo è il tempo di decode: 15–48 s a 1536² invece di 2,3 s, 32–88 s a 2048² invece di 4,3 s.
- Il corpus completo (40 immagini) e tutta la matrice di budget sono identici bit per bit all'originale.

## Perché la decode cambiava i bit

La convoluzione di PyTorch su cuDNN chiede prima l'algoritmo migliore secondo le euristiche. Se il suo spazio di lavoro non entra in memoria, non fallisce: passa all'algoritmo successivo. Il risultato resta corretto ma i bit cambiano. Sotto il limite di 5 GiB, a 1536², succede proprio questo. Con 11 GiB di budget la stessa decode è identica (Fase 4).

Le tile di diffusers non sono una via d'uscita: sono un altro calcolo, con normalizzazioni per tile e fusione dei bordi.

## La soluzione: memoria che non finisce mai

[`zimage_consumer/overflow.py`](../zimage_consumer/overflow.py) è un allocatore CUDA scritto per la sola decode. È inserito in PyTorch come pool privato (`torch.cuda.MemPool` con allocatore personalizzato):
- finché il budget lo consente, alloca in VRAM (`cudaMalloc`);
- oltre, alloca RAM pinned mappata (`cudaHostAlloc` con `cudaHostAllocMapped`). Con l'indirizzamento unificato quel puntatore è valido anche sulla GPU, quindi gli stessi kernel lo leggono e lo scrivono attraverso il PCIe.

Nessuna allocazione fallisce, quindi cuDNN tiene sempre il suo primo algoritmo, lo stesso che sceglie l'originale con memoria in abbondanza.

### Due accorgimenti contro la frammentazione

La prima versione era esatta ma usava troppa memoria: a 1536² teneva 9,6 GiB per una decode che ne usa 5,5. Anche l'allocatore normale, su una scheda libera, riserva 9,7 GiB: i blocchi grandi liberati all'inizio vengono spezzati per richieste più piccole e non si possono più rilasciare. Se la memoria non finisce mai, PyTorch non ha motivo di liberarli.

1. **`max_split_size_mb:64` durante la decode.** I blocchi grandi non vengono spezzati, quindi restano rilasciabili. L'opzione è globale: è attiva solo durante la decode e poi viene ripristinata.
2. **Un rifiuto alla prima richiesta che non entra in VRAM.** PyTorch allora rilascia i segmenti inutilizzati del pool e richiede: solo ciò che ancora non entra va in RAM.

A 1536² con 2 GiB di VRAM la memoria totale scende da 9,6 a 5,8 GiB e la RAM usata da 7,8 a 4,6 GiB. L'uscita resta identica.

### Il risultato esce dal pool

L'immagine decodificata viene copiata fuori dal pool con l'allocatore normale, poi il pool e tutta la sua memoria sono rilasciati. Nella decode il runtime alza temporaneamente il limite dell'allocatore di PyTorch: è il pool stesso a rispettare il budget, con il limite di VRAM pari a quanto il budget lascia libero.

## DiT con budget stretti

Il DiT non ha questo problema: cuBLAS e l'attenzione non cambiano algoritmo con meno memoria, al più la memoria finisce. A 2048² con 3,5 GiB finiva: le attivazioni (circa 1,8 GiB) più i 3 slot di streaming non entravano.

Ora il runtime riduce gli slot di streaming (da 3 fino a 1) quando il budget non basta. È più lento, perché caricamento e calcolo si sovrappongono meno, ma i risultati non cambiano.

## Risultati

### Corpus completo

Con il codice attuale e `--vae-tiling exact`, 5,5 GiB di VRAM e 6 GiB di cache: **40/40 immagini identiche bit per bit** al riferimento. Questo chiude anche la verifica rimasta aperta dopo la Fase 4.

### Alta risoluzione a 5,5 GiB

**8/8 identiche** (109/109 tensori ciascuna, PNG uguali).

| 4 prompt | Decode originale | Decode esatta | Totale | Picco VRAM |
|---|---:|---:|---:|---:|
| 1536² | 2,3 s | 21,7–22,0 s | 80–87 s | 5189 MiB |
| 2048² | 4,3 s (a tile) | 31,8–31,9 s | 153 s | 5095 MiB |

### Matrice di budget

Immagini: `cat-512`, `hanfu-1024`, `neon_sign-wide` (1344×768), `hanfu-1536`, `hanfu-2048`. Ogni combinazione è un processo nuovo.

| VRAM | Cache RAM | Identiche | Decode 1536² | Decode 2048² | RSS massimo |
|---:|---:|---|---:|---:|---:|
| 3,0 GiB | 0 | 4/4 (senza `neon_sign-wide`) | 48,0 s | 77,4 s | 11,5 GiB |
| 3,5 GiB | 0 | 5/5 | 17,9 s | 88,1 s | 10,9 GiB |
| 3,5 GiB | 6 GiB | 4/4 (senza 2048²) | 17,8 s | — | 11,7 GiB |
| 4,5 GiB | 0 | 5/5 | 15,4 s | 85,6 s | 8,5 GiB |
| 4,5 GiB | 6 GiB | 5/5 | 15,3 s | 85,3 s | 14,2 GiB |
| 5,5 GiB | 0 | 5/5 | 22,0 s | 32,1 s | 8,5 GiB |
| 5,5 GiB | 6 GiB | 5/5 | 22,0 s | 31,7 s | 14,4 GiB |

Note sulla tabella:
- **Il 2048² a 3,5 GiB** si fermava nel DiT per memoria esaurita; con gli slot adattivi è passato a 1 slot ed è identico (218 s). Con 6 GiB di cache non è stato ripetuto.
- **A 3,0 GiB** il 2048² usa 1 slot e nessun blocco residente: il passo resta limitato dal calcolo (137 s di denoise contro 120 s).
- **Il caso che giustifica la modalità.** A 3,0 GiB già il 1024² non sta in VRAM: 1 GiB della decode va in RAM (5,8 s invece di 0,7 s). Senza il pool, cuDNN avrebbe cambiato algoritmo in silenzio anche a 1024².

| VRAM | 2048²: slot | Residenti | RAM della decode | RSS senza cache |
|---:|---:|---:|---:|---:|
| 3,0 GiB | 1 | 0 | 9,0 GiB | 11,5 GiB |
| 3,5 GiB | 1 | 0 | 8,5 GiB | 10,9 GiB |
| 4,5 GiB | 3 | 1 | 6,0 GiB | 8,5 GiB |
| 5,5 GiB | 3 | 4 | 6,0 GiB | 8,5 GiB |

A 2048² VRAM e RAM insieme devono coprire circa 10 GiB per la sola decode. Con 3–3,5 GiB di VRAM il processo supera i 10 GiB di RAM.

Le immagini fino a 1344×768 non cambiano tempo in modo apprezzabile: la loro decode sta comunque in VRAM (0,5–0,95 s).

### Cosa costa in RAM

La RAM che la decode prende in prestito si somma alla cache dei pesi. A 2048² con 4,5–5,5 GiB di VRAM servono circa 6 GiB di RAM pinned: con 6 GiB di cache il processo arriva a 14,4 GiB. Senza cache si ferma a 8,5 GiB.

Il budget di RAM (prossimo passo) dovrà quindi tenere conto della decode: in modalità esatta, alle alte risoluzioni la cache dei pesi deve lasciare spazio alla decode.

### Il tempo dipende da dove finiscono i tensori

Più VRAM non vuol dire sempre una decode più veloce. A 1536² la decode è più rapida con 4,5 GiB (15 s) che con 5,5 GiB (22 s). Conta quali tensori finiscono in RAM, non quanti: i tensori allocati per ultimi, a piena risoluzione, sono i più letti.

Una scelta più accorta di cosa mettere in RAM potrebbe ridurre il tempo. Va studiata insieme al modello dei tempi.

**Aggiornamento.** La causa è spiegata in [budget.md](budget.md#la-decode-esatta-ad-alta-risoluzione): gli spazi di lavoro di cuDNN finiti in RAM mappata, che i kernel scrivono a 2,7 GB/s. Dal 5 dicembre `--vae-tiling exact` usa la decode pianificata ([decode.md](decode.md)): stessi bit, tempi regolari e molto più brevi, e niente più pool tranne quando uno spazio di lavoro da solo non entra in VRAM.

## Riprodurre

```bash
# Corpus completo e matrice di budget (circa 1 ora e mezza sulla VAST)
tools/exact_matrix.sh
# Una sola immagine in modalità esatta
.venv/bin/python tools/capture.py models/Z-Image-Turbo benchmarks/corpus-highres.json runs/ex \
    --runtime consumer --vram-budget-gib 4.5 --vae-tiling exact --items hanfu-2048-s42
.venv/bin/python tools/compare_runs.py runs/reference-highres runs/ex
```

## Prima prova sul portatile

Il 4 dicembre 2026, sul portatile di destinazione: RTX 3060 Laptop 6 GB, Windows 11, driver 595.79, 10,9 GiB di RAM libera. Stesso stack della VAST (torch 2.15.0+cu132, Python 3.12), pesi copiati dalla VAST e verificati con gli SHA-256 di `CONVERSION.json` (21/21). Tutte le prove sono in modalità esatta, con 5,5 GiB di budget di VRAM.

| Immagine | Cache RAM | Totale | Passo | Decode | RAM della decode | RSS massimo |
|---|---:|---:|---:|---:|---:|---:|
| 1024² (2 seed) | 0 | 38–40 s | 4,0 s | 0,8–1,1 s | 0 | 2,3 GiB |
| 1024² (3 immagini) | 6 GiB | 32 s a regime | 3,4 s | 1,0 s | 0 | 8,3 GiB |
| 1536² | 0 | 93 s | 7,8 s | 25,7 s | 2,3 GiB | 4,5 GiB |

**Cosa funziona.** Il runtime gira su Windows senza modifiche: lettore con `FILE_FLAG_NO_BUFFERING`, RAM pinned registrata, decode esatta con RAM mappata. `cudaHostAlloc` mappata regge fino a 6 GiB, a circa 0,2 s per GiB. L'unico errore era nei tool: letture di testo senza codifica esplicita, che su Windows usano cp1252 e falliscono sul corpus in cinese. Ora tutti i file di testo sono letti e scritti in UTF-8.

**Le stesse immagini con e senza cache.** Sul portatile i PNG con 6 GiB di cache sono identici a quelli senza cache: la cache non cambia i bit nemmeno qui. Sono diversi dai PNG della VAST, come atteso su una GPU diversa; l'equivalenza con l'originale sul portatile la dirà l'oracolo locale.

**Cosa è diverso dalla VAST.**
- **Il calcolo va alla stessa velocità**: 80 ms per blocco a 1024², come sulla VAST.
- **Il disco è il limite**: circa 2,3 GB/s. Senza cache ogni immagine a 1024² legge 83 GB e la GPU aspetta i pesi per 26 s su 33. Con 6 GiB di cache l'attesa scende a 18 s e il passo a 3,4 s. Con più RAM libera la cache potrebbe crescere ancora.
- **Il contesto CUDA su Windows occupa 1013 MiB**, contro poche centinaia su Linux. Con 5,5 GiB di budget restano 4,1 GiB per i tensori, quindi 7 blocchi residenti invece di 9. Qui lo schermo usa la GPU integrata (0 MiB occupati sulla NVIDIA a riposo), quindi il budget potrebbe salire verso 5,8–5,9 GiB.

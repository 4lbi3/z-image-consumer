# Fase 4: profili opzionali non esatti

Il 4 dicembre 2026 sono state misurate sulla VAST tre deviazioni opzionali dal profilo esatto delle Fasi 2 e 3:
- pesi in FP8;
- text encoder senza padding;
- decode VAE a tile per le risoluzioni oltre 1024².

Le condizioni sono le stesse delle fasi precedenti: budget VRAM di 5,5 GiB, letture `O_DIRECT`, 6 GiB di cache dei pesi salvo dove indicato. Prove e confronti visivi sono in [evidence/phase4](evidence/phase4/).

**In sintesi:**
- **FP8** produce immagini di qualità visiva simile ma con dettagli diversi, e non accelera. Il suo vantaggio è la RAM: senza cache va come il profilo esatto con 6 GiB di cache.
- **Text encoder senza padding** non vale la perdita dell'equivalenza.
- **Risoluzioni oltre 1024²** ora funzionano entro il budget, alla stessa velocità dell'originale e con il DiT esatto:
  - 1536² è decodificata a pieno formato, quasi identica all'originale (65 dB);
  - 2048² è decodificata a tile (43 dB).

## Come si misura la qualità

[`tools/quality.py`](../tools/quality.py) confronta ogni immagine con quella di riferimento. Calcola:
- **PSNR** sui pixel RGB;
- **SSIM** sulla luminanza;
- la **quota di pixel che differiscono di più di 16 livelli** su 255.

Con `--grid` produce un foglio di confronto: riferimento, candidato e differenza amplificata 4 volte.

Un PSNR da solo non dice se una differenza è grande. Serve una scala, e la scala qui è la **variazione naturale**: lo stesso runtime esatto con un altro backend dell'attenzione (`--sdpa no-flash`). Il calcolo resta corretto ma i bit sono diversi, e la differenza si amplifica negli 8 passi della diffusione.

| 24 immagini, 12 prompt a 1024² e 512² | PSNR mediano (min) | SSIM mediano (min) | Pixel con differenza > 16 |
|---|---:|---:|---:|
| Variazione naturale (altro backend dell'attenzione) | 32,0 dB (22,6) | 0,980 (0,840) | 3% |

Una deviazione è "invisibile" se sta sopra questa soglia; se sta sotto, cambia il risultato più di quanto lo cambino le scelte numeriche legittime.

## FP8

[`tools/convert_fp8.py`](../tools/convert_fp8.py) scrive una copia dei pesi in cui ogni matrice dei blocchi è in float8 e4m3, con una scala bf16 per riga. Tutto il resto resta bf16: norme, bias, embedder, embedding dei token.

| | Matrici convertite | Errore relativo per matrice | Su disco |
|---|---:|---:|---:|
| DiT | 270 | 2,6% | 5,8 GB (contro 12,3) |
| Text encoder | 252 | 2,6% | 4,2 GB (contro 7,5), di cui 0,78 GB di embedding bf16 |

Nel runtime i byte FP8 viaggiano dal disco o dalla RAM alla GPU, quindi la metà dei dati. Prima di ogni blocco vengono riportati in bf16 (`q.to(bf16) * scala`) in un buffer di lavoro condiviso. Anche i blocchi residenti in VRAM restano in FP8, quindi a parità di budget ne entrano circa il doppio: 19 invece di 9 a 1024², 22 invece di 10 a 512².

### Qualità

| 24 immagini | PSNR mediano (min) | SSIM mediano (min) | Pixel > 16 | Sotto la variazione naturale |
|---|---:|---:|---:|---:|
| FP8 solo DiT | 23,7 dB (16,8) | 0,907 (0,649) | 12% | 24/24 |
| FP8 DiT e text encoder | 22,7 dB (17,4) | 0,904 (0,674) | 13% | 24/24 |

Il [foglio di confronto](evidence/phase4/grid-fp8-dit.jpg) mostra cosa significano questi numeri. Le immagini FP8 hanno:
- la stessa composizione, lo stesso soggetto e la stessa illuminazione;
- il testo corretto (cinese e insegna al neon);
- una qualità visiva comparabile.

Cambiano invece molti dettagli: gli ornamenti dell'acconciatura, la trama della luna, gli oggetti nella vetrina. È una *variante* dell'immagine originale, circa tre volte più lontana della variazione naturale ([confronto](evidence/phase4/grid-variazione-naturale.jpg)).

### Velocità e memoria

Con 6 GiB di cache, sulle stesse 24 immagini:

| | 1024² totale (passo) | 512² totale (passo) | Blocco a 1024² |
|---|---:|---:|---:|
| Esatto | 25,9 s (2,67 s) | 7,5 s (0,72 s) | 80 ms |
| FP8 solo DiT | 25,9 s (2,84 s) | 8,4 s (0,84 s) | 85 ms |
| FP8 DiT e text encoder | 25,6 s (2,84 s) | 8,2 s (0,84 s) | 85 ms |

Sulla VAST, con la cache, FP8 non accelera: la riconversione costa 5 ms per blocco, e il disco non era più il limite.

Il suo vantaggio è la **RAM**. Sul carico misto di 8 prompt diversi della Fase 3:

| Carico misto, 8 prompt diversi | RSS | Totale | 512² | 1024² |
|---|---:|---:|---:|---:|
| Esatto, senza cache | 2,45 GiB | 189 s | 21,0 s | 26,1 s |
| Esatto, 6 GiB di cache | 8,5 GiB | 150 s | 9,6 s | 25,2 s |
| **FP8 DiT e text encoder, senza cache** | **2,24 GiB** | **144 s** | 9,6 s | 26,4 s |
| FP8 DiT e text encoder, 3 GiB di cache | 5,2 GiB | 141 s | 8,8 s | 25,6 s |

**Quando conviene:**
- **RAM libera.** Sul portatile, se la RAM libera non basta per i 6 GiB di cache, FP8 senza cache dà la velocità del profilo esatto con cache, con 6 GiB di RAM in meno.
- **PCIe.** Sul portatile il PCIe (Gen4 x4, circa 6,5 GB/s stimati) limiterà la 512² più che sulla VAST. Lì dimezzare i byte trasferiti dovrebbe pesare di più. Va misurato sul portatile.
- **Costo.** Le immagini cambiano nei dettagli, e servono altri 9,9 GB su disco.

## Text encoder senza padding: scartato

La pipeline porta ogni prompt a 512 token. Togliere il padding cambierebbe la scelta dei kernel, e con essa i bit. Il guadagno massimo però è minimo:
- il calcolo di 512 token è di circa 4 TFLOP, circa 0,15 s alla velocità della VAST;
- con tutti i pesi in RAM la fase del text encoder dura 0,55 s, quanto la sola copia dei 7 GB verso la GPU, quindi il calcolo è già nascosto dietro i trasferimenti;
- con la cache dei prompt, un prompt già visto non passa affatto dal text encoder.

Il guadagno non giustifica la perdita dell'equivalenza.

## Risoluzioni oltre 1024²

Un piccolo corpus di riferimento ([`benchmarks/corpus-highres.json`](../benchmarks/corpus-highres.json)) contiene 4 prompt a 1536² e a 2048², eseguiti con l'originale in modalità `group` sulla VAST.

### Due problemi trovati e risolti

1. **Frammentazione della VRAM a 2048².** Con 16 512 token il DiT si fermava per memoria esaurita in un feed-forward, anche se la riserva per le attivazioni bastava: al più 1,8 GiB usati (misurati senza blocchi residenti) contro 2,47 GiB riservati. Il limite era la frammentazione dell'allocatore di PyTorch.

   Il runtime ora attiva `expandable_segments` (opzione `expandable_segments=True`, predefinita). Le immagini normali restano identiche bit per bit, verificato su 4 immagini a 1024², 512² e 1344×768.

2. **Decode a pieno formato a 1536².** La stima di memoria della Fase 0 (2,4 KiB per pixel, contesto CUDA compreso) prevedeva 5,5 GB, oltre il budget. In realtà la decode a pieno formato a 1536² sta nel limite di 5 GiB dell'allocatore.

   La regola `--vae-tiling auto` è ora questa:
   - se la stima supera di oltre il 25% la memoria disponibile, la decode è a tile subito (2048²);
   - altrimenti si prova il pieno formato e, se la VRAM finisce, si ripete a tile;
   - la decode non modifica nessuno stato, quindi ripeterla è sicuro.

### Risultati

| 4 prompt | Originale (12 GB) | Consumer (5,5 GiB) | Decode | PSNR (min) | SSIM (min) |
|---|---:|---:|---|---:|---:|
| 1536² | 61,6–66,0 s | 61,4–67,8 s | pieno formato | 65,2 dB (65,1) | 0,9999 |
| 2048² | 125,9–145,7 s | 125,2–125,3 s | a tile | 43,3 dB (38,3) | 0,994 (0,983) |

- **VRAM e residenti.** Il picco di VRAM resta entro 5171 MiB. I blocchi residenti sono 7 a 1536² e 4 a 2048². A queste risoluzioni il passo è limitato dal calcolo, e il runtime va alla velocità dell'originale.
- **Il DiT è esatto anche qui.** A 1536² e a 2048² tutti i tensori sono identici bit per bit fino all'ingresso del VAE. La prima differenza è sempre `vae.decode_output`.
- **Perché 1536² non è identica.** A pieno formato manca solo l'esattezza bit per bit (65 dB, praticamente indistinguibile). La causa è il limite di VRAM: con meno memoria cuDNN sceglie un altro algoritmo di convoluzione. Prova: la stessa immagine con un budget di 11 GiB è identica bit per bit all'originale, 109/109 tensori e PNG uguale.
- **2048² a tile.** Le tile sono di 1024 px con il 25% di sovrapposizione. La differenza (43 dB) è molto sotto la variazione naturale (32 dB): la si trova solo cercandola nei bordi tra le tile ([confronto](evidence/phase4/grid-alta-risoluzione.jpg)).

## Riepilogo dei profili

| Profilo | Esatto | Quando |
|---|---|---|
| Base (Fasi 2 e 3) | sì, bit per bit, fino a 1344×768 | sempre |
| Alta risoluzione | DiT sì; decode a 1536² quasi (65 dB), a 2048² a tile (43 dB) | automatico oltre 1024² |
| Modalità esatta (`--vae-tiling exact`) | sì, bit per bit, a ogni risoluzione e budget: vedi [esatto.md](esatto.md) | modalità bit-identica |
| FP8 (`--transformer-dir`, `--text-encoder-dir`) | no: variante con dettagli diversi | RAM scarsa, o PCIe lento (da misurare sul portatile) |

## Riprodurre

```bash
# Conversione FP8 (circa 10 GB su disco)
.venv/bin/python tools/convert_fp8.py models/Z-Image-Turbo models/Z-Image-Turbo-fp8 --component transformer
.venv/bin/python tools/convert_fp8.py models/Z-Image-Turbo models/Z-Image-Turbo-fp8 --component text_encoder
# Una esecuzione FP8 e la sua qualità rispetto al riferimento
.venv/bin/python tools/capture.py models/Z-Image-Turbo benchmarks/corpus.json runs/fp8 --runtime consumer \
    --ram-cache-gib 6 --transformer-dir models/Z-Image-Turbo-fp8/transformer \
    --text-encoder-dir models/Z-Image-Turbo-fp8/text_encoder
.venv/bin/python tools/quality.py runs/reference-group runs/fp8 --grid runs/fp8/grid.png
# Alta risoluzione: riferimento e runtime
.venv/bin/python tools/capture.py models/Z-Image-Turbo benchmarks/corpus-highres.json runs/reference-highres --runtime group
.venv/bin/python tools/capture.py models/Z-Image-Turbo benchmarks/corpus-highres.json runs/highres --runtime consumer --ram-cache-gib 6
```

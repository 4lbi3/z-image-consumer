# La decode esatta pianificata

La modalità esatta deve dare l'immagine dell'originale bit per bit con qualsiasi budget di VRAM. Per la decode VAE a pieno formato, fino al 4 dicembre la soluzione era il *pool* di [esatto.md](esatto.md): ogni allocazione che non entrava in VRAM finiva in RAM *pinned* mappata. Era esatta, ma lenta e irregolare. Il motivo è spiegato in [budget.md](budget.md#la-decode-esatta-ad-alta-risoluzione): gli spazi di lavoro di cuDNN finivano in RAM, dove la GPU scrive a 2,7 GB/s.

Ora la decode è **pianificata operazione per operazione** ([`zimage_consumer/decode.py`](../zimage_consumer/decode.py)). Prove ed esecuzioni sono del 4–5 dicembre 2026, sulla VAST (RTX 3060 12 GB). Dati in [evidence/decode](evidence/decode/).

**In sintesi:**
- **97 decode su 97 identiche all'originale**, da 512² a 2048², con VRAM da 0,3 a 6 GiB.
- **Molto più veloce:** a 2048² con 5 GiB di VRAM 9,8 s invece di 32 s; a 1536² con 4–4,5 GiB 2,9 s invece di 12–15 s.
- **Tempo regolare:** a parità di risoluzione e limite, le immagini differiscono di 0,1 s.
- **Prevedibile:** il pianificatore esegue la decode a secco e ottiene esattamente le decisioni di quella vera.

## Come funziona

Il decoder di diffusers viene rieseguito come sequenza esplicita delle stesse operazioni: convoluzioni, GroupNorm, SiLU, somme residue, upsampling e l'attenzione del blocco centrale. Prima di ogni operazione si decide dove stanno i tensori:

1. **Lo spazio di lavoro di cuDNN resta in VRAM.** Per una convoluzione bf16 NCHW è grande quanto ingresso più uscita. È il tensore che i kernel scrivono e rileggono di più.
2. **Se la VRAM non basta, i tensori che servono dopo vanno in RAM con una copia.** Prima il ramo residuo, poi l'ingresso dell'operazione.
3. **Se manca ancora spazio, l'uscita va direttamente in RAM mappata.** Il kernel la scrive una volta sola, e l'operazione successiva la rilegge a velocità PCIe.
4. **Solo se lo spazio di lavoro da solo non entra** la convoluzione gira nel pool di prima, con lo spazio di lavoro in RAM. È il caso lento.

**Perché i bit restano quelli dell'originale.** I kernel e i loro argomenti sono quelli di `Decoder.forward`:
- `F.conv2d` è `cudnn_convolution` più il bias. Qui l'uscita viene passata già allocata (`cudnn_convolution.out`) e il bias viene aggiunto come fa PyTorch.
- L'upsampling *nearest* per 2 è una copia di ogni valore in un blocco 2×2.
- SiLU e somma residua sono calcolate sul posto. Danno gli stessi valori: la somma bf16 non dipende dall'ordine degli addendi.

Cambiano solo gli indirizzi dei tensori, mai gli algoritmi.

**Una scorciatoia scartata.** Con convoluzioni NHWC lo spazio di lavoro sparirebbe. A 1024² e oltre danno gli stessi bit delle NCHW, a 512² no: su 35 convoluzioni, 12 differiscono, perché cuDNN sceglie un altro algoritmo. Non è una garanzia, quindi non si usano.

**La RAM host sta fuori dall'allocatore di PyTorch.** I buffer sono `cudaHostAlloc` mappati, visti come tensori CUDA tramite `__cuda_array_interface__` e riusati durante la decode, perché il pinning costa quanto copiare i dati. Il motivo per non usare l'allocatore è una misura sulla VAST: PyTorch conta la memoria host di un pool personalizzato contro la VRAM nel suo controllo `set_per_process_memory_fraction`. Con un limite di 0,6 GB, 3 GiB di RAM host nel pool danno *out of memory*.

Con il pool di prima, quindi, su una scheda da 6 GB una decode a 2048² poteva fallire. Al limite di PyTorch, infatti, si sommavano:
- la VRAM usata;
- i 4–6 GiB di RAM del pool.

Oggi il pool resta solo per il caso 4. La decode controlla prima che VRAM e spazio di lavoro stiano insieme nel totale della scheda: se non ci stanno si ferma con un errore, invece di lasciare che cuDNN cambi algoritmo. Il pianificatore rifiuta in anticipo queste configurazioni.

## La matrice sulla VAST

[`tools/decode_matrix.sh`](../tools/decode_matrix.sh) decodifica i latenti salvati da `capture.py --save-only vae.decode_input` sotto molti limiti di VRAM, solo il decoder. [`tools/decode_check.py`](../tools/decode_check.py) confronta lo SHA-256 dell'uscita bf16 con quello del riferimento (`vae.decode_output` nei manifest di `runs/reference-group` e `runs/reference-highres`).

Le immagini sono 13:
- 512²: 1;
- 1024²: 2;
- 1344×768: 2;
- 1536²: 4;
- 2048²: 4.

**Tutte le 84 decode pianificate e le 13 di riferimento sono identiche all'originale.**

Tempi di decode, mediana delle immagini, nella colonna "pianificata" (seconda esecuzione della matrice, con il codice finale; la prima dava gli stessi tempi entro il 3%); per confronto, il pool di prima nella mappa di [budget.md](budget.md) (`decode-map.tsv`). La VRAM è quella lasciata alla decode, oltre ai pesi del decoder.

| Risoluzione | VRAM | Pianificata | RAM host | Pool di prima (con la sua VRAM, se diversa) |
|---|---:|---:|---:|---:|
| 1024² | 2 GiB | 1,6 s | 0,5 GiB | 5,9 s (2,5 GiB) |
| 1024² | 1 GiB | 7,4 s | 2,2 GiB* | 7,0 s (1,5 GiB) |
| 1024² | 0,3 GiB | 29,6 s | 2,2 GiB* | — |
| 1536² | 5–6 GiB | 1,5 s | 0 | 21,7 s (5 GiB) |
| 1536² | 4–4,5 GiB | 2,9 s | 1,1 GiB | 11,6–15,1 s |
| 1536² | 2,5–3 GiB | 5,1–6,1 s | 2,2 GiB | 24,5–48,2 s |
| 1536² | 1,5 GiB | 25,8 s | 5,1 GiB* | 43,6 s |
| 1536² | 1 GiB | 45,4 s | 5,1 GiB* | — |
| 2048² | 4,5–6 GiB | 9,1–11,1 s | 4,0 GiB | 31,7–78,0 s |
| 2048² | 4 GiB | 29,7 s | 9,0 GiB* | — |
| 2048² | 3 GiB | 46,2 s | 9,0 GiB* | 66,1 s (3,5 GiB) |
| 2048² | 2 GiB | 80,7 s | 9,0 GiB* | 77,5 s (2,5 GiB) |
| 2048² | 1,5 GiB | 88,8 s | 9,0 GiB* | — |

\* Con lo spazio di lavoro in RAM (caso 4). La RAM host indicata è il massimo tra i tensori pianificati e lo spazio di lavoro, sommati.

Il caso 4 è un limite fisico della decode esatta: una singola convoluzione chiede più spazio di lavoro della VRAM disponibile.

| Risoluzione | Spazio di lavoro più grande |
|---|---:|
| 1024² | 1 GiB |
| 1536² | 2,25 GiB |
| 2048² | 4 GiB |

Sopra quella soglia la decode è veloce. Sotto, costa circa 2,4 s per GiB di spazio di lavoro in RAM, per ogni convoluzione che non entra.

Le soglie, dalle esecuzioni a secco. La VRAM è quella lasciata alla decode: il budget meno contesto CUDA, margine e pesi del decoder.

| Risoluzione | Tutto in VRAM | Niente spazio di lavoro in RAM | Sotto: RAM host |
|---|---:|---:|---:|
| 1024² | da 2,2 GiB | da 1,1 GiB | 1,25 GiB + 1 GiB di spazio di lavoro |
| 1536² | da 4,9 GiB | da 2,3 GiB | 2,8 GiB + 2,25 GiB |
| 2048² | da 8,6 GiB | da 4,1 GiB | 5 GiB + 4 GiB |

## Il modello per il pianificatore

Le decisioni dipendono solo dalle forme e dal limite. `PlannedDecode.plan` esegue lo stesso codice su tensori *meta*, senza calcolare, in circa un millisecondo. Ne ricava:
- la RAM host;
- i byte pinnati, copiati, letti e scritti in RAM dai kernel;
- le convoluzioni con lo spazio di lavoro in RAM.

**Sulle 84 decode della matrice l'esecuzione a secco ha preso esattamente le decisioni di quella vera.**

Il tempo è quello della decode in VRAM più:

```
pinnati × pin_s_per_GiB + copiati / decode_move_Bps + letti / decode_read_Bps
    + scritti / decode_write_Bps + spazio di lavoro in RAM × decode_scratch_s_per_GiB
```

**La calibrazione** ([`tools/calibrate.py`](../tools/calibrate.py)) misura le quattro velocità da sola:
- copie;
- lettura e scrittura di un kernel in RAM mappata;
- una convoluzione 1024² con lo spazio di lavoro in RAM.

Dentro la decode, però, copie e scritture sono più lente che da sole: 2,2–2,4 volte sulla VAST a seconda dell'esecuzione, perché si intrecciano col calcolo. Per questo la calibrazione esegue anche una decode pianificata di prova (1024² con 1 GiB di VRAM) e corregge con quel fattore le due velocità.

[`tools/decode_fit.py`](../tools/decode_fit.py) confronta il modello con la matrice ([fit-check.txt](evidence/decode/fit-check.txt), [fit-check-fitted.txt](evidence/decode/fit-check-fitted.txt)):

| Profilo | Errore mediano | 90° percentile |
|---|---:|---:|
| Calibrato (VAST: copie 2,9 GB/s, scritture 1,1 GB/s, spazio di lavoro 2,35 s/GiB) | +7,0% | 31,8% |
| Ricavato dalla matrice stessa (copie 2,0 GB/s, scritture 1,7 GB/s, spazio di lavoro 2,5 s/GiB) | +1,0% | 18,7% |

Il profilo calibrato sbaglia quasi sempre per eccesso, cioè dalla parte sicura per il pianificatore. Gli errori maggiori sono sulle decode brevi, dove pesano poco sul tempo dell'immagine: per esempio 4,1 s previsti contro 2,9 s misurati a 1536² con 4 GiB. Sulle decode lunghe l'errore resta sotto il 10%: a 2048² con 1,5 GiB, 93,9 s previsti contro 88,8 s misurati.

La RAM prevista è il massimo dei tensori pianificati più lo spazio di lavoro in RAM: un limite superiore.

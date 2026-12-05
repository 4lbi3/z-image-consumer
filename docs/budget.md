# Budget di VRAM e RAM, e modello dei tempi

Il punto 2 del piano: dai due cursori, VRAM e RAM, a una configurazione concreta del runtime e a una previsione di tempo e memoria, **prima** di generare. Lavoro del 4 dicembre 2026, sulla VAST (RTX 3060 12 GB); calibrazione e prove sul portatile in fondo.

## Cosa fa il pianificatore

[`zimage_consumer/budget.py`](../zimage_consumer/budget.py) riceve:

- la richiesta: VRAM per l'intera scheda, RAM per l'intero processo, risoluzione, modalità;
- l'**inventario dei pesi**: la dimensione di ogni unità che il runtime carica (71 unità: 35 strati del text encoder, 32 blocchi del DiT, 2 context refiner, la base del DiT, il decoder del VAE), letta dalle intestazioni safetensors in pochi millisecondi;
- il **profilo della macchina**: quello che cambia da un computer all'altro, misurato una volta da [`tools/calibrate.py`](../tools/calibrate.py).

E restituisce:

- la configurazione: blocchi residenti in VRAM, slot di streaming, dimensione della cache in RAM e quali unità contiene;
- i picchi previsti di VRAM e di RAM, compresa la parte della decode esatta che va in RAM;
- il tempo previsto, diviso in encode, caricamento dei residenti, denoise (primo passo e passo a regime) e decode;
- se la richiesta non sta nel budget, il motivo e il minimo necessario.

```
$ python -m zimage_consumer.budget --machine profilo.json --size 1024x1024 --vram 5.5 --ram 8
1024x1024  VRAM 5.5 GiB  RAM 8.0 GiB  mode exact
  transformer: 9 resident blocks, 3 slots, 4224 tokens
  RAM cache: 5.1 GiB (0 transformer blocks, 23 text layers)
  peaks: VRAM 5.1 GiB, RAM 7.7 GiB
  time: 24 s = encode 0.8 + denoise 21.9 (step 2.64, compute) + decode 0.8

$ python -m zimage_consumer.budget --machine profilo.json --size 2048x2048 --vram 4 --ram 6
does not fit: RAM: 2048x2048 needs at least 9.0 GiB (the process without caches, 6.2 GiB of it for the exact decode)
```

Con `--table` stampa la griglia VRAM × RAM dei tempi per una risoluzione: è quello che mostreranno i cursori dell'interfaccia.

**Le scelte sono quelle del runtime.** Le regole che decidono blocchi residenti, slot e contenuto della cache sono funzioni di `budget.py` (`transformer_layout`, `cache_priority`, `fill_cache`) e il runtime chiama le stesse funzioni: quello che il pianificatore prevede è quello che gira. Nessuna di queste scelte cambia i bit dell'immagine (la modalità esatta lo dimostra sotto ogni budget, vedi [esatto.md](esatto.md)): decidono solo dove aspettano i pesi e in che ordine vengono copiati.

**La cache è decisa per ogni immagine.** Il pianificatore prova tutte le ripartizioni della RAM tra blocchi del DiT e strati del text encoder e tiene la più veloce; il runtime la applica con `configure_cache` prima dell'immagine. Se l'immagine successiva ha un'altra risoluzione la cache si riorganizza: le unità che escono vengono liberate, quelle nuove lette al primo uso.

## Il modello dei tempi

Il denoise è una catena: un thread legge le unità dal disco (o le prende dalla cache) in due buffer pinned, uno stream di copia le porta negli slot della GPU, lo stream di calcolo esegue i blocchi in ordine. Il pianificatore la **simula evento per evento** (`budget.simulate`), con le stesse attese del runtime:

- una copia in uno slot aspetta che il calcolo abbia finito con l'unità precedente di quello slot;
- una lettura dal disco aspetta che il suo buffer pinned sia stato copiato;
- il calcolo di un blocco aspetta la sua copia.

Una formula semplice, «il massimo tra calcolo e disco», non basta: con 3 slot il lettore non può andare più avanti di poche unità, e quando la cache serve molti blocchi di fila il disco resta fermo e poi diventa il collo di bottiglia. Il vecchio stimatore adattivo usava proprio quella formula e sottostimava l'attesa.

Gli ingressi della simulazione:

| Grandezza | Come si ottiene |
|---|---|
| Byte di ogni unità | inventario dei pesi |
| Velocità del disco, letture senza cache del SO | calibrazione |
| Velocità delle copie host → GPU | calibrazione |
| Tempo di un blocco del DiT, `a·token + b·token²` (il termine quadratico è l'attenzione) | calibrazione, con pesi casuali della forma giusta |
| Decode VAE in VRAM, `c + a·Mpixel + b·Mpixel²` | calibrazione |
| Costi fissi: per passo (embedder, strato finale, scheduler), primo passo (la GPU risale di frequenza), fuori dalle fasi | calibrazione, con un'immagine 512² vera |
| RAM del processo senza cache | calibrazione |

## Verifica sulla VAST

Gli esperimenti delle fasi precedenti hanno lasciato 291 immagini con la configurazione completa e i tempi misurati (corpus, sweep della cache, matrice di budget della modalità esatta, alta risoluzione). [`tools/collect_runs.py`](../tools/collect_runs.py) le raccoglie, [`tools/model_check.py`](../tools/model_check.py) ricava il profilo della VAST e poi rigioca ogni immagine nel modello con la configurazione con cui era stata eseguita.

Errore della previsione rispetto alla misura (mediana; 90° percentile dell'errore assoluto):

| | Mediana | 90° percentile |
|---|---:|---:|
| Passo a regime | −3,0% | 10,0% |
| Denoise | −3,0% | 8,5% |
| Totale | −2,8% | 7,2% |
| RAM di picco | −0,1% | 11,2% |

L'errore è quasi tutto nelle situazioni di passaggio: la prima immagine di un processo, quando la cache si riempie, e soprattutto la decode esatta ad alta risoluzione (sotto).

## La decode esatta ad alta risoluzione

In modalità esatta la decode a pieno formato che non entra in VRAM usa RAM mappata (vedi [esatto.md](esatto.md)). Restava un'anomalia: a volte più VRAM rendeva la decode più lenta. La spiegazione è sotto; non si eliminava con una regola semplice, e la soluzione è stata pianificare la decode ([decode.md](decode.md)).

**La causa.** Una convoluzione bf16 NCHW chiede a cuDNN uno spazio di lavoro grande quanto il suo ingresso più la sua uscita: cuDNN calcola in NHWC e traspone entrambi. A 1536² la convoluzione dell'upsampler a 256 canali chiede 2,3 GiB, quelle a 128 canali 1,1–1,7 GiB. I kernel scrivono e rileggono quello spazio molte volte. Se finisce in RAM mappata, una convoluzione passa da 40 ms a 1,5–6,6 s. Le attivazioni invece vengono scritte e lette circa una volta per operazione.

Due misure sulla VAST (RTX 3060, PCIe 3.0 x16):

| Dalla GPU verso la RAM mappata | Velocità |
|---|---:|
| Lettura (somma di un tensore) | 13,2 GB/s, quanto il PCIe |
| Scrittura (riempimento) | 2,7 GB/s |
| Lettura più scrittura (SiLU) | 2,2 GB/s |
| GroupNorm | 1,5 GB/s |

La RAM *write-combined* (`cudaHostAllocWriteCombined`) dà esattamente gli stessi numeri.

**Con il pool, che cosa finisce in RAM dipende da dettagli.** L'allocatore di PyTorch riusa i blocchi liberati, quindi lo stesso tensore cade in VRAM o in RAM a seconda della storia delle allocazioni precedenti. Una mappa di 45 decode (1024², 1536², 2048²; limite di VRAM da 0,8 a 5 GiB) lo mostra. Tutte le decode sono identiche bit per bit, ma a 1536² il tempo va da 6 a 48 s e a 2048² da 32 a 100 s, senza un andamento regolare con la VRAM.

**Una regola provata e scartata.** Riservare la VRAM agli spazi di lavoro, riconoscendoli dalla dimensione durante ogni convoluzione, manda più attivazioni in RAM. Le scritture lente le rendono care, e la frammentazione aumenta la memoria totale. Il risultato è più lento in 16 casi su 26 e non più regolare. Il codice non è stato tenuto.

**La soluzione: la decode pianificata** ([decode.md](decode.md)). Il decoder viene eseguito operazione per operazione con gli stessi kernel, e ogni operazione decide prima dove stanno i suoi tensori: lo spazio di lavoro di cuDNN resta in VRAM, le attivazioni che non entrano vanno in RAM con una copia o vengono scritte lì una volta sola. Tutte le 97 decode di prova sono identiche all'originale; a 2048² con 5 GiB di VRAM la decode passa da 32 a 9,8 s e il tempo diventa regolare.

**Il modello.** Il pianificatore esegue la decode a secco (`PlannedDecode.plan`, sugli stessi limiti del runtime) e ne ricava la RAM host e i byte che attraversano il PCIe; il tempo è la decode in VRAM più quei trasferimenti, alle velocità della calibrazione. Sulla matrice della VAST l'errore mediano è +0,7%; le decode con lo spazio di lavoro in RAM sono sovrastimate fino al 27%. L'unico caso lento resta quello fisico: una convoluzione il cui spazio di lavoro da solo supera la VRAM disponibile (1536² sotto circa 2,3 GiB, 2048² sotto circa 4 GiB di VRAM per la decode).

## Il pianificatore al comando, sulla VAST

[`tools/budget_matrix.sh`](../tools/budget_matrix.sh) dà al runtime solo il budget: `capture.py --vram-budget-gib V --ram-gib R --machine profilo.json`. Prima di ogni immagine `budget.plan` sceglie la cache e il runtime la applica. Il profilo è quello prodotto da `tools/calibrate.py` sulla VAST. In ogni processo le risoluzioni si alternano (512², 1024², 1344×768, poi 1536² in un processo a parte), quindi la cache si riorganizza tra un'immagine e l'altra.

La prima matrice, del 4 dicembre, usava ancora il pool per la decode esatta; quella con la decode pianificata è nella sezione successiva.

| VRAM | RAM | Identiche all'originale | RSS massimo (previsto) | Totale misurato / previsto |
|---:|---:|---|---:|---|
| 5,5 GiB | 4 GiB | 3/3; 1536² rifiutata (servono 4,9 GiB) | 3,89 (3,7) | 512² 20,1/21 · 1024² 26,7/27 · wide 26,2/26 |
| 5,5 GiB | 8 GiB | 4/4 | 7,74 (7,6) | 15,3/16 · 26,6/27 · 26,0/26 · 1536² 84,8/82 (72–96) |
| 5,5 GiB | 12 GiB | 4/4 | 11,71 (11,6) | 18,3/18 · 25,4/26 · 24,9/25 · 1536² 87,4/85 (76–99) |
| 4,0 GiB | 6 GiB | 4/4 | 5,88 (5,7) | 20,7/22 · 26,4/27 · 25,8/26 · 1536² 76,5/89 (75–109) |
| 3,5 GiB | 10 GiB | 4/4 | 9,65 (9,6) | 17,6/18 · 25,7/35* · 25,0/34* · 1536² 80,7/96 (79–119) |

Tempi in secondi. Report completo e manifest in [evidence/budget](evidence/budget/).

- **Bit:** tutte le immagini sono identiche all'originale.
- **RAM:** non ha mai superato il budget, e la previsione sbaglia al massimo di 0,2 GiB.
- **Tempi:** fuori dalla decode esatta in RAM, previsione e misura differiscono al massimo del 5%.
- **I due casi con l'asterisco.** A 3,5 GiB la decode 1024² entrava in VRAM, mentre il modello la dava per esclusa. Dopo questa matrice la soglia è diventata `2920 byte × pixel` di VRAM: con la soglia nuova la previsione è 25 s per entrambi.
- **A 1536² la decode in RAM cade sempre dentro l'intervallo previsto.** La previsione di RAM è prudente: con la regola finale, 1536² con 4 GiB di VRAM e 6 GiB di RAM verrebbe rifiutata (ne chiede 6,3), anche se la misura si è fermata a 5,8.

## Con la decode pianificata, sulla VAST

La stessa matrice, il 5 dicembre, con la decode pianificata ([decode.md](decode.md)), il profilo ricalibrato e una 2048² in ogni configurazione. Le previsioni vengono dalla prima calibrazione della decode, con una sola decode di prova; la calibrazione attuale ne usa due e cambia solo il tempo previsto della decode. Tempi in secondi. Report e manifest in [evidence/decode](evidence/decode/).

| VRAM | RAM | Identiche | RSS massimo (previsto) | 512² · 1024² · wide | 1536² | 2048² |
|---:|---:|---|---:|---|---|---|
| 5,5 GiB | 4 GiB | 4/4 | 3,65 (3,6) | 20,5/21 · 26,6/27 · 26,0/26 | 63,8/62 | rifiutata: servono 6,7 GiB di RAM |
| 5,5 GiB | 8 GiB | 5/5 | 7,71 (7,6) | 15,3/16 · 26,7/27 · 26,1/26 | 66,7/65 | 134,3/132 |
| 5,5 GiB | 12 GiB | 5/5 | 11,81 (11,7) | 18,3/19 · 25,4/26 · 24,8/26 | 69,3/68 | 133,0/131 |
| 4,0 GiB | 6 GiB | 4/4 | 5,69 (5,6) | 20,5/22 · 26,3/27 · 25,7/26 | 67,5/66 | rifiutata: servono 11,7 GiB |
| 3,5 GiB | 10 GiB | 4/4 | 9,73 (9,6) | 17,6/18 · 25,6/27 · 25,0/26 | 70,0/69 | rifiutata: servono 11,7 GiB |
| 3,0 GiB | 12 GiB | 5/5 | 11,67 (11,6) | 18,9/20 · 25,3/26 · 24,7/25 | 73,2/72 | 186,1/178 (164–197) |

- **Bit:** 27 immagini su 27 identiche all'originale.
- **RAM:** sempre sotto il budget; la previsione sbaglia al massimo di 0,15 GiB. Nella prima esecuzione di questa matrice, a 3,0/12 il processo era arrivato a 12,85 GiB a 2048²: la decode teneva in RAM buffer pinnati già liberi. Ora li rilascia prima di pinnarne di nuovi, e il pianificatore conta il massimo di quelli tenuti; a 3,0/12 la RSS è 11,53 GiB.
- **Tempi:** previsione e misura differiscono al massimo del 7%; la 2048² più lenta (3,0/12, con lo spazio di lavoro in RAM) cade dentro l'intervallo previsto. 1536² costa ora 64–73 s invece di 77–87 s.
- **1536² con 5,5 GiB di VRAM e 4 GiB di RAM** ora entra: la decode pianificata chiede molta meno RAM del pool.
- **2048²** richiede almeno 4 GiB di RAM per la decode con 5,5 GiB di VRAM; con 3,0–4,0 GiB di VRAM la decode ha lo spazio di lavoro in RAM e ne servono 9. Il pianificatore lo dice prima di partire.

## Sul portatile

RTX 3060 Laptop 6 GB, 24 GB di RAM, NVMe, Windows 11. La calibrazione (`python tools/calibrate.py models/Z-Image-Turbo profilo.json`, circa due minuti più un'immagine 512²) ha dato:

| Misura | Portatile | VAST |
|---|---:|---:|
| Contesto CUDA | 1014 MiB | 113 MiB |
| Copie verso la GPU | 5,3 GB/s | 13,2 GB/s |
| Disco | 1,8 GB/s (prova), 2,0 GB/s (immagine) | 3,7 GB/s |
| Blocco del DiT a 4128 token (1024²) | 88 ms | 82 ms |
| Decode in RAM mappata, per GiB | 14,7 s | 8,2 s |
| RAM del processo senza cache | 2,2 GiB | 2,4 GiB |

Il calcolo è quasi lo stesso della VAST; cambiano il disco e il PCIe. Senza cache il portatile è sempre fermo ad aspettare i pesi.

Due correzioni sono nate qui:

- La decode di calibrazione a 1280² (9,4 s invece di circa 1 s) era vicina al limite di VRAM e cuDNN aveva scelto un altro algoritmo. La calibrazione ora usa solo dimensioni lontane dal limite.
- La velocità del disco cambia da una sessione all'altra (2,3 GB/s nella prova di fumo, 2,0 oggi). La calibrazione la prende dall'immagine vera, che legge 80 GB, invece che dalla prova breve.

**Il pianificatore al comando.** Budget di 5,8 GiB di VRAM (il desktop usa la GPU integrata) e 9 GiB di RAM, tre immagini nello stesso processo e la 1536² in un processo a parte:

| Immagine | Totale misurato / previsto | RSS massimo (previsto) | PNG |
|---|---|---:|---|
| hanfu 1024² (prima del processo) | 36,1 / 34 s | 8,62 (8,6) | uguale alla prova di fumo |
| gatto 1024² | 32,2 / 29 s | 8,63 (8,6) | uguale alla prova di fumo |
| insegna 1344×768 | 31,7 / 29 s | 8,63 (8,6) | nessuna prova precedente |
| hanfu 1536², decode esatta in RAM | 87,8 / 107 s (87–135) | 8,22 (8,6) | uguale alla prova di fumo |

- **RAM:** sotto il budget, entro 0,05 GiB dalla previsione.
- **Bit:** sul portatile l'originale non gira, quindi il confronto è con le immagini delle prove precedenti, fatte con cache e budget diversi: le tre che esistevano hanno lo stesso SHA-256.
- **Tempi:** il passo a regime è sottostimato di circa l'8% (2,9 s previsti, 3,2 misurati). La decode esatta a 1536² costa meno di quanto dice la prova di calibrazione: la misura cade sul bordo basso dell'intervallo.

Su tutte le 11 immagini del portatile, rigiocate nel modello con la loro configurazione ([laptop-check.txt](evidence/budget/laptop-check.txt)): totale +5,2% di mediana e 18,9% al 90° percentile; RAM −0,7% e 4,7%. L'errore grande è nella decode esatta e nelle prime immagini dei processi.

Tempi previsti sul portatile con la calibrazione del 5 dicembre, quella con la decode pianificata (`python -m zimage_consumer.budget --machine profilo.json --size 1024x1024 --table`), in secondi; «–» = rifiutata per la RAM:

| VRAM \ RAM | 4 GiB | 6 GiB | 8 GiB | 10 GiB | 12 GiB | 16 GiB |
|---:|---:|---:|---:|---:|---:|---:|
| **1024²** | | | | | | |
| 3,0 GiB | 55 | 46 | 37 | 31 | 30 | 29 |
| 4,0 GiB | 46 | 37 | 30 | 29 | 28 | 27 |
| 5,5 GiB | 40 | 31 | 30 | 29 | 28 | 28 |
| **1536²** | | | | | | |
| 3,0 GiB | – | – | 160 | 159 | 158 | 158 |
| 3,5 GiB | – | – | 101 | 100 | 99 | 98 |
| 4,0 GiB | – | 70 | 69 | 68 | 68 | 68 |
| 5,5 GiB | 69 | 68 | 67 | 66 | 66 | 66 |
| **2048²** | | | | | | |
| 4,0 GiB | – | – | – | – | 287 | 285 |
| 5,0–5,5 GiB | – | – | – | – | 193 | 191 |
| 6,0 GiB | – | – | 139 | 138 | 137 | 137 |

Rispetto alla tabella fatta con il pool ([evidence/budget](evidence/budget/)):
- 1024² non ha più il salto tra 4,0 e 4,5 GiB di VRAM.
- 2048² ora entra in 8 GiB di RAM, purché alla decode restino almeno 4,1 GiB di VRAM: sul portatile servono 5,8 GiB di budget. Prima ne servivano almeno 10,6.
- Sotto quella soglia, la convoluzione più grande ha lo spazio di lavoro in RAM: servono 12 GiB di RAM e la previsione è pessimista ([decode.md](decode.md#sul-portatile)).

**Il pianificatore al comando, con la decode pianificata.** Immagini complete con `--machine` e il profilo nuovo:

| Budget | Immagine | Totale misurato / previsto | Decode | RSS massimo (previsto) |
|---|---|---|---:|---:|
| 5,8 GiB / 9 GiB | hanfu 1536² | 74,8 / 70 s | 3,7 s | 8,67 (8,6) |
| 3,5 GiB / 9 GiB | hanfu 1536², spazio di lavoro in RAM | 99,3 / 101 s (90–120) | 29,4 s | 8,10 (8,6) |
| 5,8 GiB / 9 GiB | hanfu 2048² | 148,9 / 140 s (139–142) | 12,5 s | 8,70 (8,6) |

La 2048² in modalità esatta, con 9 GiB di RAM, prima non era possibile sul portatile. Il passo del DiT a 16 512 token è sottostimato del 5%: 16,4 s misurati contro 15,5 previsti.

La stessa 1536² con 5,8/9 GiB e il pool richiedeva 87,8 s. La RAM resta sempre sotto il budget.

**Bit.** Le due 1536² sono identiche, in tutti i 109 tensori, alle 1536² fatte prima sul portatile con il pool. Non sono identiche al riferimento della VAST, ma la differenza comincia dai latenti iniziali: il rumore generato sulla GPU cambia da una scheda all'altra. La decode, invece, è identica all'originale anche sul portatile, partendo dagli stessi latenti (vedi sopra). Per un confronto completo sul portatile serve ancora un oracolo locale, cioè l'originale eseguito sulla stessa scheda.

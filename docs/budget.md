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

In modalità esatta la decode a pieno formato che non entra in VRAM usa RAM mappata (vedi [esatto.md](esatto.md)). Restava un'anomalia: a volte più VRAM rendeva la decode più lenta. Ora è spiegata, ma non si elimina con una regola semplice.

**La causa.** Una convoluzione bf16 NCHW chiede a cuDNN uno spazio di lavoro grande quanto il suo ingresso più la sua uscita: cuDNN calcola in NHWC e traspone entrambi. A 1536² la convoluzione dell'upsampler a 256 canali chiede 2,3 GiB, quelle a 128 canali 1,1–1,7 GiB. I kernel scrivono e rileggono quello spazio molte volte. Se finisce in RAM mappata, una convoluzione passa da 40 ms a 1,5–6,6 s. Le attivazioni invece vengono scritte e lette circa una volta per operazione.

Due misure sulla VAST (RTX 3060, PCIe 3.0 x16):

| Dalla GPU verso la RAM mappata | Velocità |
|---|---:|
| Lettura (somma di un tensore) | 13,2 GB/s, quanto il PCIe |
| Scrittura (riempimento) | 2,7 GB/s |
| Lettura più scrittura (SiLU) | 2,2 GB/s |
| GroupNorm | 1,5 GB/s |

La RAM *write-combined* (`cudaHostAllocWriteCombined`) dà esattamente gli stessi numeri.

**Che cosa finisce in RAM dipende da dettagli.** L'allocatore di PyTorch riusa i blocchi liberati, quindi lo stesso tensore cade in VRAM o in RAM a seconda della storia delle allocazioni precedenti. Una mappa di 45 decode (1024², 1536², 2048²; limite di VRAM da 0,8 a 5 GiB) lo mostra. Tutte le decode sono identiche bit per bit, ma a 1536² il tempo va da 6 a 48 s e a 2048² da 32 a 100 s, senza un andamento regolare con la VRAM.

**Una regola provata e scartata.** Riservare la VRAM agli spazi di lavoro, riconoscendoli dalla dimensione durante ogni convoluzione, manda più attivazioni in RAM. Le scritture lente le rendono care, e la frammentazione aumenta la memoria totale. Il risultato è più lento in 16 casi su 26 e non più regolare. Il codice non è stato tenuto.

**Il modello.** La RAM della decode è prevista per eccesso e il tempo come intervallo:

- **RAM:** se la decode non entra, va in RAM `3200 byte × pixel − VRAM disponibile`, ma almeno `1040 byte × pixel`, lo spazio di lavoro più grande. Sulla mappa la previsione non è mai sotto la misura e la supera al massimo di 2,1 GiB (a 2048²).
- **Tempo:** decode in VRAM, più 8,2 s per GiB in RAM (valore calibrato sulla VAST), con un intervallo da 0,5× a 1,7× su quella parte. Il valore viene da una decode di prova della calibrazione: 1024² con 0,8 GiB di VRAM, che sulla VAST costa per GiB quanto il caso tipico a 1536² e 2048².

Il pianificatore lo dice esplicitamente:

```
1536x1536  VRAM 5.5 GiB  RAM 8.0 GiB  mode exact
  transformer: 7 resident blocks, 3 slots, 9344 tokens
  RAM cache: 2.9 GiB (3 transformer blocks, 6 text layers)
  peaks: VRAM 5.1 GiB, RAM 7.6 GiB (decode 2.2 GiB in RAM)
  time: 82 s = encode 2.0 + denoise 55.9 (step 6.89, compute) + decode 21.2; between 72 and 96 s (exact decode in RAM)
```

**Come si potrebbe fare meglio.** Si potrebbe sostituire l'allocazione automatica con una decode pianificata: eseguire il decoder modulo per modulo, con gli stessi kernel, decidendo dove tiene i tensori. Gli spazi di lavoro resterebbero sempre in VRAM, e le attivazioni che non entrano verrebbero spostate in RAM con copie DMA (13 GB/s) invece di essere scritte direttamente dai kernel. Il tempo diventerebbe regolare e probabilmente molto più breve. Resta un limite fisico: a 2048² la convoluzione dell'upsampler da sola chiede 4 GiB di spazio di lavoro più 4 GiB tra ingresso e uscita.

## Il pianificatore al comando, sulla VAST

[`tools/budget_matrix.sh`](../tools/budget_matrix.sh) dà al runtime solo il budget: `capture.py --vram-budget-gib V --ram-gib R --machine profilo.json`. Prima di ogni immagine `budget.plan` sceglie la cache e il runtime la applica. Il profilo è quello prodotto da `tools/calibrate.py` sulla VAST. In ogni processo le risoluzioni si alternano (512², 1024², 1344×768, poi 1536² in un processo a parte), quindi la cache si riorganizza tra un'immagine e l'altra.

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

Tempi previsti per un'immagine 1024² sul portatile, in secondi (`python -m zimage_consumer.budget --machine profilo.json --size 1024x1024 --table`):

| VRAM \ RAM | 4 GiB | 6 GiB | 8 GiB | 10 GiB | 12 GiB | 16 GiB |
|---:|---:|---:|---:|---:|---:|---:|
| 3,0 GiB | – | 69 | 60 | 53 | 52 | 50 |
| 4,0 GiB | 64 | 55 | 47 | 44 | 43 | 42 |
| 4,5 GiB | 42 | 33 | 30 | 29 | 28 | 28 |
| 5,5 GiB | 38 | 31 | 30 | 29 | 28 | 28 |
| 6,0 GiB | 37 | 31 | 30 | 29 | 29 | 28 |

Il salto tra 4,0 e 4,5 GiB di VRAM è la decode 1024², che sotto 4,5 GiB non entra più e va in RAM mappata. A 2048² la modalità esatta chiede almeno 10,6 GiB di RAM, 8,2 dei quali per la decode: sul portatile, con 11–12 GiB liberi, è al limite. Sono i due punti dove la decode pianificata (sopra) cambierebbe di più.

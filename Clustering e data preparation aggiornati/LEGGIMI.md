# Clustering aggiornato e commentato

## Cosa c'è nella cartella

| File | Contenuto |
|---|---|
| `Data under & prep.ipynb` | Preparazione dei dati; crea i quattro CSV `seller_*.csv` |
| `Clustering_Center.ipynb` | K-Means, Bisecting K-Means, X-Means |
| `Clustering_Density.ipynb` | DBSCAN, OPTICS |
| `Clustering_Hierarchical.ipynb` | Gerarchico, HDBSCAN e confronto finale |
| `seller_info_dm1_2627.csv` | Dati originali |
| `seller_prepared*.csv`, `seller_target.csv` | Dati preparati, identici a quelli di prima |

I notebook sono già eseguiti, con tabelle e grafici salvati. Per rieseguirli basta lasciare tutti i file nella stessa cartella: i tre notebook di clustering leggono i CSV già presenti, quindi l'ordine non conta. Servono da mezzo minuto a circa 6 minuti per notebook. Provati con numpy, pandas, matplotlib, seaborn, scipy e scikit-learn 1.10 (HDBSCAN richiede almeno la 1.3).

## Come riconoscere le modifiche

- **[NUOVO]**: sezioni, celle o commenti aggiunti.
- **[AGGIORNATO]**: testi o codice corretti.
- Ogni cella di codice inizia ora con `COSA FA` e, dove serve, `PERCHÉ` e `COME LEGGERE`. Dove non c'è un'etichetta, il calcolo è quello originale e sono cambiati solo i commenti.
- Le correzioni minime (refusi, nomi di file) non hanno etichetta e sono elencate in fondo.

## Modifiche principali

| Tema | Cosa è cambiato | Dove |
|---|---|---|
| Distanze nel gerarchico | Tabella con euclidea, Manhattan, coseno e mista, con complete e average, più tre dendrogrammi. Ward resta la scelta; coseno con average è un'alternativa valida | Hierarchical 1.2-bis |
| DBSCAN e numero di proprietari | Risultato mantenuto, presentato come limite. Aggiunta l'analisi senza `owner_count_median` | Density 4, 4.1, 4.2, 7 |
| Il limite è nei dati | Prova di controllo: con i gruppi lontani il doppio, DBSCAN e HDBSCAN ne ritrovano il 97% | Density 4.3, Hierarchical 2.5 |
| Silhouette 0,19 | Confronto con dati uniformi e colonne mescolate | Center 3.7 |
| Normalizzazione | Z-score mantenuto, confrontato con il min-max | Center 2.4 |
| Outlier rimasti | Corretta la frase "senza outlier estremi": sono 347 venditori, ma i cluster non cambiano (99,8%) | Center 2.5, Hierarchical 3.5 |
| K=2 e K=3 | Discussi insieme, con il Calinski-Harabasz | Center 3.6 |
| Preparazione | Motivate imputazione, PCA ed eliminazione di `dominant_wheel_system` | Prep 2.2, 4.8 |
| Uso dei CSV | La distanza mista parte da `seller_prepared.csv`; per DBSCAN il file cluster va usato dopo aver scelto poche colonne | Prep, note finali |
| Purity e NMI | Tolte, perché non sono nelle slide; resta l'entropia. Il rango medio è ricalcolato su 8 criteri | Hierarchical 3.2, 3.5, 4 |

## Correzioni minori

- Nomi di file che non esistono più (`Secondo_tentativo`, `SecondoTry`) sostituiti con quelli attuali.
- Density 2.3: silhouette senza `price_median` circa 0.08; oscilla tra 0.079 e 0.084 da un'esecuzione all'altra, senza effetti sulla scelta delle colonne.
- Spiegata la funzione `accordo`: può abbinare due cluster allo stesso, quindi va letta con la tabella incrociata.
- Tempi di esecuzione scritti a mano tolti dove dipendono dal computer.
- Prep 2.5: descrizione delle distribuzioni (`mileage_median` ha due gruppi; non tutte le variabili sono concentrate nella prima classe).
- Prep 2.7: `hatchback` era ripetuto due volte e la mediana del prezzo delle berline è circa 12 000, non 7 000.
- Prep 3.2: `back_legroom_median` = 0 riguarda due pickup e un furgone, quindi non è "impossibile"; resta trattato come mancante.
- Prep: il CSV originale viene cercato accanto al notebook o in `classificazione_regressione/`.

## Da sapere

L'abbinamento uno a uno dei cluster (`quota_uno_a_uno`), come la funzione `accordo` già presente, non è nelle slide: serve solo a contare quanti venditori restano nello stesso gruppo. Accanto c'è quasi sempre la tabella incrociata.

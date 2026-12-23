# Classificazione e regressione · DM1 2026/27

Ogni riga del [dataset][A] descrive l'inventario di un venditore. Usiamo lo stesso insieme di 9.690 venditori per addestrare i modelli e gli stessi 4.153 venditori per il test. La [consegna, p. 9][G] richiede la classificazione del rating e il confronto tra regressione semplice e multipla.

## Come riprodurre le analisi

Aprire Jupyter nella cartella che contiene `seller_info_dm1_2627.csv` e i tre notebook. Eseguire tutte le celle di **00** dall'inizio. A quel punto **01** e **02** possono essere eseguiti in qualunque ordine, ciascuno con un proprio kernel. Per leggere grafici e risultati già salvati basta aprire i notebook.

| Notebook | Cosa produce | Dove leggere i risultati |
|---|---|---|
| [00 · Preparazione](00_Preparazione_modelli.ipynb) | Applica le regole fisse di pulizia, divide i venditori e salva i dati per i modelli | §§ 3–5 per divisione, mancanti e file condivisi |
| [01 · Classificazione](01_Classificazione.ipynb) | Stima `seller_rating_class` con albero, KNN e Naive Bayes | § 2 per la forward selection, § 6 per la scelta, § 7 per gli errori e § 9 per la sintesi |
| [02 · Regressione](02_Regressione.ipynb) | Stima `price_median` con regressione lineare, Ridge, Lasso, albero e KNN | §§ 3.6–3.7 per la scelta, § 4 per gli errori e § 6 per la sintesi |

**Se manca la cartella dei dati o se si usano file precedenti alla preparazione attuale, eseguire 00.** I file in `dati_modelli/` conservano le categorie originali e i valori mancanti. I notebook 01 e 02 stimano mediane, categorie frequenti, codifica, standardizzazione e soglie dei quantili dove necessario, usando solo la parte di addestramento di ciascun fold. Le trasformazioni sono poi applicate alla validazione. Per il test vengono stimate sull'intero training.

**Ambiente del progetto** con Python 3.12.14, NumPy 2.3.5, pandas 2.2.3, Matplotlib 3.10.8, seaborn 0.13.2, scikit-learn 1.8.0, IPython 9.19.1 e ipykernel 7.4.0. In un ambiente Python 3.12 dedicato si possono installare le stesse dipendenze con il comando seguente.

```bash
python -m pip install numpy==2.3.5 pandas==2.2.3 matplotlib==3.10.8 seaborn==0.13.2 scikit-learn==1.8.0 ipython==9.19.1 ipykernel==7.4.0
```

La ricerca del notebook 01 richiede diversi minuti e usa al massimo 9 processi. Con poca memoria impostare `N_JOBS = 1` nella sezione 2.4. Il notebook usa anche joblib e threadpoolctl, installati con scikit-learn. I risultati di 01 sono stati ricalcolati con Python 3.12.16 e scikit-learn 1.8.0. Con versioni diverse delle librerie alcuni numeri possono cambiare. Se si modificano i dati o le griglie occorre aggiornare anche le interpretazioni e le tabelle in Markdown.

## Risultati da discutere

| Compito | Criterio sul training | Modello scelto | Risultato sul test |
|---|---|---|---|
| Rating | Massima F1 macro media sui 5 fold esterni | Naive Bayes categorico, 7 numeriche, fino a 4 intervalli, Laplace | F1 macro 0,430 · accuracy 0,510 · AUC macro 0,608 |
| Prezzo | Minimo MSE medio su log(1 + prezzo) nei 5 fold | KNN, 7 attributi standardizzati, 15 vicini, distanza Manhattan, pesi inversi alla distanza | R² log 0,930 · MSE log 0,02683 · R² originale 0,891 · MAE originale 2.540 |

- **Rating.** Prevedere sempre `medium` dà accuracy 0,547 e F1 macro 0,236. Dando pari peso alle tre classi, Naive Bayes ottiene il punteggio migliore in tutti e cinque i fold esterni. Sul test riconosce 166 dei 774 veri `low`.
- **Prezzo.** La retta semplice usa la percorrenza mediana e ha un MAE di 5.400 unità di prezzo. Il KNN scende a 2.540. Per tornare alla scala originale usiamo `np.expm1`. Il controllo successivo con `front_legroom_median` migliora leggermente la validazione. La variante a otto attributi rimane esplorativa e non viene valutata sul test.
- **Limiti comuni.** Le regole di pulizia e l'elenco delle variabili da trasformare con `log1p` derivano dall'[esplorazione del gruppo][D] sull'archivio completo. Una versione precedente aveva già consultato lo stesso test. In questi notebook il codice carica le risposte di test per la valutazione dopo la scelta dei modelli, ma una verifica indipendente richiederebbe nuovi dati.

## Come abbiamo scelto le variabili per il rating

Per albero, KNN e Naive Bayes categorico partiamo separatamente da zero attributi. A ogni passo proviamo ciascuna delle variabili rimaste, ripetendo la ricerca degli iperparametri sui medesimi cinque fold interni. Teniamo l'aggiunta migliore soltanto se aumenta la F1 macro media. Tutte le dummy di una categorica entrano insieme. Il numero di attributi emerge dalla ricerca.

| Modello | Attributi finali | F1 macro CV esterna | F1 macro test | Accuracy test | Precision macro test | Recall macro test | AUC macro test |
|---|---:|---:|---:|---:|---:|---:|---:|
| Sempre medium | 0 | 0,2358 | 0,2358 | 0,5473 | 0,1824 | 0,3333 | 0,5000 |
| Albero di decisione | 6 | 0,4031 | 0,3802 | 0,4980 | 0,3970 | 0,3865 | 0,5657 |
| KNN | 7 | 0,3935 | 0,3886 | 0,4931 | 0,3995 | 0,3917 | 0,5846 |
| Naive Bayes categorico | 7 | 0,4417 | 0,4296 | 0,5098 | 0,4409 | 0,4274 | 0,6082 |

In ciascun fold esterno ripetiamo la selezione su 7.752 venditori e valutiamo sui 1.938 esclusi. La configurazione per il test deriva da una ricerca separata su tutti i 9.690 venditori di training. Nel § 2.4 di 01 si leggono le aggiunte e il primo rifiuto. Il § 9 riporta tutti gli attributi scelti.

- **Albero.** Sul gruppo finale di sei attributi prevalgono i vincoli durante la crescita, con almeno 30 casi per tentare la divisione e 10 per foglia. In ogni passo confrontiamo 20 configurazioni estratte con seme fisso e 7 livelli di potatura successiva, incluso zero.
- **KNN.** Fra 32 configurazioni prevalgono Manhattan, 7 vicini e voto uniforme. Usiamo lo stesso ordinamento dei primi 89 vicini in tutte le fasi per gestire le distanze uguali in modo coerente.
- **Naive Bayes.** Fra 12 configurazioni prevalgono quattro quantili richiesti. Per la cilindrata si formano tre intervalli. A parità di sette attributi e quattro quantili, Laplace cambia 0 etichette su 9.690 nella CV interna. Entrambe le F1 macro valgono 0,440623. A parità di punteggio la griglia privilegia la correzione per evitare probabilità nulle.

Sul test, rispetto al [notebook precedente](https://github.com/rnini-uni/DMDRAFT/blob/c8e9b5faf33e236048f8f3447124cea6f363e4f2/classificazione_regressione/01_Classificazione.ipynb), la F1 macro dell'albero passa da 0,390 a 0,380, quella del KNN da 0,396 a 0,389 e quella di Naive Bayes da 0,418 a 0,430. Il vecchio confronto su dieci fold usava configurazioni già scelte. Per questo le precedenti medie di CV e quelle esterne attuali misurano procedure diverse. Anche il confronto sullo stesso test è descrittivo, perché cambiano sia la selezione sia la ricerca dei parametri.

## Dove controllare le prove

Le cartelle seguenti vengono ricreate localmente durante l'esecuzione. I file omonimi sono aggiornati a ogni esecuzione completa.

| File | Contenuto |
|---|---|
| `dati_modelli/train.csv`, `test.csv`, `colonne.json` | Venditori dei due insiemi, gruppi di attributi e nomi delle colonne trasformate |
| `log/log_classificazione.csv` | Prove di classificazione. Filtrare la colonna `esito` per `MODELLO FINALE` |
| `log/clf_forward_passi.csv` | Candidata migliore, incremento, accettazione e parametri a ogni passo. Fold 0 per il training completo, 1–5 per i fold esterni |
| `log/clf_cv_esterna.csv`, `log/clf_forward_frequenze.csv` | Metriche per fold e frequenze di selezione |
| `log/clf_laplace.csv`, `log/clf_confusione_*.csv` | Effetto di Laplace nella CV interna e conteggi per classe sul test |
| `log/log_regressione.csv` | Prove di regressione. Cercare `scelto` nella fase `3.7 confronto finale` |
| `log/clf_grid_*.csv`, `log/regressione_grid_*.csv` | Combinazioni di parametri valutate. Nelle griglie di regressione gli errori sono negativi perché la ricerca massimizza il punteggio |
| `log/clf_risultati_test.csv`, `log/regressione_test.csv` | Risultati dei finalisti e delle baseline sul test |

## Riferimenti alle lezioni

Materiali del [corso DM1][W]. Le pagine indicano la posizione nel PDF. Le celle dei laboratori si contano da 1 includendo il Markdown. I link dei laboratori scaricano archivi ZIP.

| Argomento | Slide e laboratorio |
|---|---|
| Forward selection (pp. 20–22), mancanti, codifica, logaritmo e standardizzazione | [02 · Preparazione][P], pp. 20–22, 29–36, 38, 42 e 45–47. [21 ottobre][U], Titanic, celle 22–29 e 100–104, anche per Spearman |
| Distanze e KNN | [03 · Similarità][S], pp. 4–8 e 16. [09 · KNN][K], pp. 5–7 e 13. [19 novembre][C], KNN e Naive Bayes, celle 18–23 e 56–64 |
| Naive Bayes gaussiano e categorico, discretizzazione e correzione di Laplace | [10 · Naive Bayes][B], pp. 9–14. [19 novembre][C], KNN e Naive Bayes, celle 67–95 |
| Stratificazione, validazione, metriche, curve e intervalli | [11 · Valutazione][V], pp. 7–16, 19–27, 30–46 e 48–54. [19 novembre][C], albero, cella 38 e KNN e Naive Bayes, celle 29–41 |
| Alberi, ricerca dei parametri e potatura | [12 · Alberi][T], pp. 26–43 e 92–103. [19 novembre][C], albero, celle 49–50, 56–87 e 93–100 |
| Regressione lineare, Ridge, Lasso, albero, KNN e metriche | [13 · Regressione][R], pp. 3–18, 51–54 e 57–58. [3 dicembre][L], regressione, celle 5–39 |

**Scelte del gruppo.** Le soglie di pulizia, il limite dell'1% per le categorie rare, la divisione stratificata comune ai due compiti, gli insiemi di attributi, le griglie specifiche e i criteri di selezione sono decisioni per questo dataset. In classificazione la funzione `prepara` apprende le trasformazioni nel training di ogni fold. In regressione usiamo le `Pipeline` di scikit-learn. La validazione a due livelli applica i principi delle lezioni 02 e 11. Il numero di fold e la regola di arresto sono scelte del progetto.

**Adattamenti tra lezioni.** In regressione usiamo la ricerca dei parametri, le opzioni del KNN per distanza e pesi e la potatura trattate nel laboratorio di classificazione. Il confronto appaiato della slide 11, p. 54 è applicato alle differenze di F1 macro, accuracy e MSE. Gli intervalli sono indicativi perché i campioni di addestramento dei fold si sovrappongono e vengono confrontate più coppie.

[W]: https://didawiki.cli.di.unipi.it/doku.php/dm/start
[D]: https://github.com/rnini-uni/DMDRAFT/blob/4103022e165d07eb23bfcd2e4f74f15f702df4a7/Data%20under%20%26%20prep.ipynb
[G]: https://didawiki.cli.di.unipi.it/lib/exe/fetch.php/dm/dm1_project_guidelines_26_27.pptx.pdf
[A]: https://didawiki.cli.di.unipi.it/lib/exe/fetch.php/dm/dm1_26_27_dataset.zip
[P]: https://didawiki.cli.di.unipi.it/lib/exe/fetch.php/dm/02_dm1_data_preparation_2025_26.pdf
[S]: https://didawiki.cli.di.unipi.it/lib/exe/fetch.php/dm/03_dm1_data_similarity.pdf
[K]: https://didawiki.cli.di.unipi.it/lib/exe/fetch.php/dm/09_dm1_knn_2026_27.pdf
[B]: https://didawiki.cli.di.unipi.it/lib/exe/fetch.php/dm/10_dm1_naive_bayes_2026_27.pdf
[V]: https://didawiki.cli.di.unipi.it/lib/exe/fetch.php/dm/11_dm1_classification_eval_2026_27.pdf
[T]: https://didawiki.cli.di.unipi.it/lib/exe/fetch.php/dm/12_dm1_decision_trees_2026_27.pdf
[R]: https://didawiki.cli.di.unipi.it/lib/exe/fetch.php/dm/13_dm1_linear_regression_2026_27.pdf
[U]: https://didawiki.cli.di.unipi.it/lib/exe/fetch.php/dm/21.10.26_data_understanding_2026_lecture_in_class.zip
[C]: https://didawiki.cli.di.unipi.it/lib/exe/fetch.php/dm/19.11.26_classification_2026_lecture_in_class.zip
[L]: https://didawiki.cli.di.unipi.it/lib/exe/fetch.php/dm/03.12.26_regression-pattern_mining-rule-based_clasifier_2026_lecture_in_class.zip

# Classificazione e regressione · DM1 2026/27

Ogni riga del [dataset][A] descrive l'inventario di un venditore. Usiamo lo stesso insieme di 9.690 venditori per addestrare i modelli e gli stessi 4.153 venditori per il test. La [consegna, p. 9][G] richiede la classificazione del rating e il confronto tra regressione semplice e multipla.

## Come riprodurre le analisi

Aprire Jupyter nella cartella che contiene `seller_info_dm1_2627.csv` e i tre notebook. Eseguire tutte le celle di **00** dall'inizio. A quel punto **01** e **02** possono essere eseguiti in qualunque ordine, ciascuno con un proprio kernel. Per leggere grafici e risultati già salvati basta aprire i notebook.

| Notebook | Cosa produce | Dove leggere i risultati |
|---|---|---|
| [00 · Preparazione](00_Preparazione_modelli.ipynb) | Applica le regole fisse di pulizia, divide i venditori e salva i dati per i modelli | §§ 3–5 per divisione, mancanti e file condivisi |
| [01 · Classificazione](01_Classificazione.ipynb) | Stima `seller_rating_class` con albero, KNN e Naive Bayes | § 6 per la scelta, § 7 per gli errori e § 9 per la sintesi |
| [02 · Regressione](02_Regressione.ipynb) | Stima `price_median` con regressione lineare, Ridge, Lasso, albero e KNN | §§ 3.6–3.7 per la scelta, § 4 per gli errori e § 6 per la sintesi |

**Chi ha già eseguito la versione precedente deve rieseguire 00.** I nuovi file in `dati_modelli/` conservano le categorie originali e i valori mancanti. I notebook 01 e 02 stimano mediane, categorie frequenti, codifica, standardizzazione e soglie dei quantili dove necessario, usando solo la parte di addestramento di ciascun fold. Le trasformazioni sono poi applicate alla validazione. Per il test vengono stimate sull'intero training.

**Ambiente verificato** con Python 3.12.14, NumPy 2.3.5, pandas 2.2.3, Matplotlib 3.10.8, seaborn 0.13.2, scikit-learn 1.8.0, IPython 9.19.1 e ipykernel 7.4.0. In un ambiente Python 3.12 dedicato si possono installare le stesse dipendenze con il comando seguente.

```bash
python -m pip install numpy==2.3.5 pandas==2.2.3 matplotlib==3.10.8 seaborn==0.13.2 scikit-learn==1.8.0 ipython==9.19.1 ipykernel==7.4.0
```

Le ricerche dei parametri possono richiedere diversi minuti. Con versioni diverse delle librerie alcuni numeri possono cambiare. Se si modificano i dati o le griglie occorre aggiornare anche le interpretazioni e le tabelle in Markdown.

## Risultati da discutere

| Compito | Criterio sul training | Modello scelto | Risultato sul test |
|---|---|---|---|
| Rating | Massima F1 macro media sui 10 fold comuni ai finalisti | Naive Bayes categorico, 17 numeriche discretizzate con fino a 4 intervalli | F1 macro 0,418 · accuracy 0,483 · AUC macro 0,598 |
| Prezzo | Minimo MSE medio su log(1 + prezzo) nei 5 fold | KNN, 7 attributi standardizzati, 15 vicini, distanza Manhattan, pesi inversi alla distanza | R² log 0,930 · MSE log 0,02683 · R² originale 0,891 · MAE originale 2.540 |

- **Rating.** Prevedere sempre `medium` dà un'accuracy di 0,547 e una F1 macro di 0,236. Abbiamo dato pari peso alle tre classi. Naive Bayes riconosce 162 dei 774 veri `low`. Il vantaggio di F1 macro sul KNN è incerto nel confronto appaiato.
- **Prezzo.** La retta semplice usa la percorrenza mediana e ha un MAE di 5.400 unità di prezzo. Il KNN scende a 2.540. Per tornare alla scala originale usiamo `np.expm1`. Il controllo successivo con `front_legroom_median` migliora leggermente la validazione. La variante a otto attributi rimane esplorativa e non viene valutata sul test.
- **Limiti comuni.** Le regole di pulizia e l'elenco delle variabili da trasformare con `log1p` derivano dall'[esplorazione del gruppo][D] sull'archivio completo. Una versione precedente aveva già consultato lo stesso test. In questi notebook il codice carica le risposte di test per la valutazione dopo la scelta dei modelli, ma una verifica indipendente richiederebbe nuovi dati.

## Dove controllare le prove

Le cartelle seguenti vengono ricreate localmente durante l'esecuzione. I file omonimi sono aggiornati a ogni esecuzione completa.

| File | Contenuto |
|---|---|
| `dati_modelli/train.csv`, `test.csv`, `colonne.json` | Venditori dei due insiemi, gruppi di attributi e nomi delle colonne trasformate |
| `log/log_classificazione.csv` | Prove di classificazione. Filtrare la colonna `esito` per `MODELLO FINALE` |
| `log/log_regressione.csv` | Prove di regressione. Cercare `scelto` nella fase `3.7 confronto finale` |
| `log/clf_grid_*.csv`, `log/regressione_grid_*.csv` | Combinazioni di parametri valutate. Nelle griglie di regressione gli errori sono negativi perché la ricerca massimizza il punteggio |
| `log/clf_risultati_test.csv`, `log/regressione_test.csv` | Risultati dei finalisti e delle baseline sul test |

## Riferimenti alle lezioni

Materiali del [corso DM1][W]. Le pagine indicano la posizione nel PDF. Le celle dei laboratori si contano da 1 includendo il Markdown. I link dei laboratori scaricano archivi ZIP.

| Argomento | Slide e laboratorio |
|---|---|
| Scelta delle variabili, mancanti, codifica, logaritmo e standardizzazione | [02 · Preparazione][P], pp. 20–22, 29–36, 38, 42 e 45–47. [21 ottobre][U], Titanic, celle 22–29 e 100–104, anche per Spearman |
| Distanze e KNN | [03 · Similarità][S], pp. 4–8 e 16. [09 · KNN][K], pp. 5–7 e 13. [19 novembre][C], KNN e Naive Bayes, celle 18–23 e 56–64 |
| Naive Bayes gaussiano e categorico, discretizzazione e correzione di Laplace | [10 · Naive Bayes][B], pp. 9–14. [19 novembre][C], KNN e Naive Bayes, celle 67–95 |
| Stratificazione, validazione, metriche, curve e intervalli | [11 · Valutazione][V], pp. 7–16, 19–27, 30–46 e 48–54. [19 novembre][C], albero, cella 38 e KNN e Naive Bayes, celle 29–41 |
| Alberi, ricerca dei parametri e potatura | [12 · Alberi][T], pp. 26–43 e 92–103. [19 novembre][C], albero, celle 49–50, 56–87 e 93–100 |
| Regressione lineare, Ridge, Lasso, albero, KNN e metriche | [13 · Regressione][R], pp. 3–18, 51–54 e 57–58. [3 dicembre][L], regressione, celle 5–39 |

**Scelte del gruppo.** Le soglie di pulizia, il limite dell'1% per le categorie rare, la divisione stratificata comune ai due compiti, gli insiemi di attributi, le griglie specifiche e i criteri di selezione sono decisioni per questo dataset. Le `Pipeline` di scikit-learn applicano le trasformazioni entro i fold.

**Adattamenti tra lezioni.** In regressione usiamo la ricerca dei parametri, le opzioni del KNN per distanza e pesi e la potatura trattate nel laboratorio di classificazione. Il confronto appaiato della slide 11, p. 54 è applicato alle differenze di F1 macro, accuracy e MSE. Gli intervalli sono indicativi perché i campioni di addestramento dei fold si sovrappongono e la scelta dei parametri utilizza gli stessi venditori.

### NOTE DI BRUNO
- Le 10 variabili passate ai modelli per la classificazione sono fondamentalmente scelte a caso, andrebbero giustificate.
- Per l'albero da capire se preferiamo il pruning prima o dopo (quindi se vogliamo che l'albero cresca e poi lo potiamo o evitiamo che cresca del tutto, come e' attualmente)
- Da spiegare bene e rivedere naive bayes (fasce scelte con cross-validation)
- La correzione di laplace non fa veramente un cazzo nel nostro dataset, da capire se vogliamo tenerla per amore del metodo oppure no
- Test consultato in versioni precedenti del progetto, male male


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

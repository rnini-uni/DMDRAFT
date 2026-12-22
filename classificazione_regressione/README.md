# Classificazione e regressione

## Ordine di esecuzione
Mettere `seller_info_dm1_2627.csv` nella stessa cartella ed eseguire i notebook dall'alto in basso ("Run All"), in quest'ordine:

| Notebook | Che cosa fa | Durata indicativa |
|---|---|---|
| `00_Preparazione_modelli.ipynb` | applica le decisioni del gruppo, divide in training e test, salva `dati_modelli/` | pochi secondi |
| `01_Classificazione.ipynb` | prevede `seller_rating_class` con Decision Tree, KNN e Naive Bayes | circa 5 minuti |
| `02_Regressione.ipynb` | prevede `price_median` con modelli lineari, albero e KNN | circa 3 minuti |

Il 01 e il 02 sono indipendenti tra loro, ma entrambi richiedono il 00. Librerie: `numpy`, `pandas`, `matplotlib`, `seaborn`, `scikit-learn` (provato con la 1.10). I numeri possono cambiare leggermente con versioni diverse.

Le variabili `n_listings`, `price_median`, `daysonmarket_median` e poche altre sono in scala `log1p`: per tornare all'unità originale si usa `np.expm1`.

## Modelli scelti
- **Classificazione:** Naive Bayes categorico con 4 bin.
  - Ribilanciare le classi (oversampling o undersampling) potrebbe essere utile: con il KNN, rispetto a Naive Bayes, in cross-validation la F1 macro sale da 0.425 a circa 0.44 e l'AUC da 0.614 a 0.647, mentre l'accuracy scende da 0.488 a circa 0.455; a lezione però non è stato spiegato per bene, quindi non lo usiamo.
- **Regressione:** KNN con `k=15`, distanza Manhattan, pesi `distance` e 7 variabili. È il migliore tra gli insiemi provati.

Tutte le scelte sono fatte in cross-validation sul training. I limiti, compreso il fatto che il test era già stato visto in una versione precedente, sono nella sintesi in fondo a ogni notebook.

## Cartella `log/`
- `log_classificazione.csv` e `log_regressione.csv`: una riga per ogni tentativo, con parametri, metriche, esito e motivo. Il modello di classificazione finale è la riga con esito `MODELLO FINALE`; per la regressione è la riga `scelto` della fase `3.7 confronto finale`.
- `*_grid_*.csv`: tutte le combinazioni provate in ogni ricerca di parametri.
- `clf_grid_prima_esecuzione_*.csv`: griglie di una prima esecuzione, poi accorciate per ridurre i tempi.
- `clf_risultati_test.csv` e `regressione_test.csv`: risultati finali sul test.

## Da dove vengono i metodi
| Metodo | Fonte sul didawiki |
|---|---|
| KNN, scaling, `k = √N`, peso dei vicini | slide 09, lab 19/11 |
| Naive Bayes gaussiano e su variabili discretizzate, correzione di Laplace | slide 10, lab 19/11 |
| Cross-validation, intervalli di confidenza, confronto sugli stessi fold, ROC | slide 11, lab 19/11 |
| Decision Tree, Gini ed entropia, pruning (`ccp_alpha`), rasoio di Occam | slide 12, lab 19/11 |
| Regressione lineare, Ridge, Lasso, albero e KNN per la regressione, R2, MSE, MAE | slide 13, lab 3/12 |

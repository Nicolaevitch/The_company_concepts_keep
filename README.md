# The Company Concepts Keep

Code for *The Company Concepts Keep: Semantic Neighbourhoods and Conceptual Clusters in 18th-Century France*
(M. de Jurquet, C. Castellon, A. Ravier, G. Roe — DH2027 submission).

Interactive results: https://modern-obtic.sorbonne-universite.fr/cluster-visu/constellations/

## Overview

For 1,552 concept-words, we build in each period a **neighbourhood** (the word's fifty nearest neighbours),
group neighbourhoods into **clusters** with multilayer Infomap, and follow both through the century with
three measures: **density**, **stability** and **renewal**. Five models are compared (Word2Vec and four
BERT models), all trained or fine-tuned on the same balanced sub-corpora. No alignment of vector spaces
is used: only ranked neighbour lists are compared across periods.

## Pipeline

| Step | Script | What it does |
|---|---|---|
| 1 | `corpus_balancing/pipeline_2/step_t0_budget_tokens_genre.py` | Token budget per period and genre |
| 2 | `corpus_balancing/pipeline_2/step_t1_sample_and_train.py --jeux B` | Draws balanced sub-corpora of whole works (≈9.35 M tokens per period, 10 genres) and trains one Word2Vec per period (CBOW, 300 d, window 8, min count 50, 10 epochs, negative 10) |
| 3 | `neighbourhoods_clusters/pipeline_principale/step1_finetune_bert.py` | Fine-tunes CamemBERT, D'AlemBERT, FlauBERT and Europeana BERT on each sub-corpus (masked language modelling, 2 epochs, embeddings and six lower layers frozen, lr 5e-5, batch 16, 5 % validation) |
| 4 | `neighbourhoods_clusters/pipeline_bulles/etape_0_voisins.py` | 100 nearest neighbours of every word, per model and period. Word2Vec: `step_c1_mutual_knn_diagnostic.py`. BERT: `step2_bert_voisins.py` (prototype = mean of the last four layers over up to 300 occurrences; words with ≥ 20 occurrences in every period; anisotropy correction by mean-centring and removing seven principal components) |
| 5 | `etape_1_bulles.py` | Neighbourhoods (fifty nearest neighbours, spelling variants of the concept-word removed) and their density, stability and renewal |
| 6 | `etape_2_clusters.py` | Clusters: bipartite graph linking each neighbourhood to its concept-word and twenty nearest neighbours; multilayer Infomap over the ten periods (grid: 10/20 neighbours, Markov time 1/0.85/0.7, r = 0/0.05/0.15/0.3; reported setting: 20, 1, 0.05) |
| 7 | `etape_3_web.py` | Exports the data read by the website |

Steps 5–7 accept `--modeles` and `--exclure 1789-1802` (edge-effect check). Run from `neighbourhoods_clusters/`.

## Notes

- Paths to the corpus and outputs are set in `corpus_balancing/pipeline_principale/config.py` and
  `neighbourhoods_clusters/chemins.py`; adapt them to your environment.
- The ModERN corpus, the trained models and the computed outputs are not included.
- `site/` holds the English website; `pipeline_bulles/web/` holds the page templates used by step 7.
- Code comments and log messages are in French.

## Funding

ERC Consolidator Grant 101043369 (ModERN). https://modern.huma-num.fr/

## Fine-tuning setup

`step1_finetune_bert.py` looks for `config.py`, `corpus_common.py` and `tei_cleaning_common.py` in the folder given by
the `PIPELINE_CODE_DIR` environment variable. In this repository, that folder is `corpus_balancing/preparation_corpus/`:

    PIPELINE_CODE_DIR=corpus_balancing/preparation_corpus python3 neighbourhoods_clusters/pipeline_principale/step1_finetune_bert.py

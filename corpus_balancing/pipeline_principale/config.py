"""
CONFIGURATION PARTAGÉE — Simplified_pipeline_ahead_of_their_time
==================================================================
Un seul endroit pour les chemins, les périodes et les constantes
communes. Tous les scripts du dossier font `import config`.

Organisation du projet : un dossier de SCRIPTS par étape (celui-ci,
preparation_corpus/, puis plus tard d'autres), et UN SEUL dossier de
DONNÉES partagé, corpus/, à la racine du projet — qu'il s'agisse de
données brutes produites par les scripts (metadata_detailed.csv, corpus
nettoyé...) ou de données utiles déposées/curées à la main
(genre_macro_mapping.csv, noise_denylist.csv) :

    Simplified_pipeline_ahead_of_their_time/
        preparation_corpus/         scripts (dont ce fichier)
        corpus/                     TOUTES les données
            genre_macro_mapping.csv     déposé à la main
            noise_denylist.csv          curé à la main (étape 3)
            metadata/                   sortie étape 1
            by_work/, clean/, manifest.csv   sortie étape 2
            centrality/                  sortie 02b (centrality_degree.csv)
            lemma/                       sortie 03

Les deux chemins racines peuvent être surchargés par variables
d'environnement (utile pour tester sur un mini-corpus sans toucher
au vrai) :
    PIPELINE_DIR         dossier de travail du pipeline (racine du projet)
    PIPELINE_SOURCE_DIR  dossier des fichiers .tei bruts
"""

import os
from pathlib import Path

# ==============================================================================
# CHEMINS
# ==============================================================================

PROJECT_DIR = Path(os.environ.get(
    "PIPELINE_DIR",
    "/data/corpora/mdejurquet/Simplified_pipeline_ahead_of_their_time"))

SOURCE_DIR = Path(os.environ.get(
    "PIPELINE_SOURCE_DIR",
    "/data/corpora/mdejurquet/modern_all"))

# Dossier de données partagé, unique pour tout le projet
DATA_DIR = PROJECT_DIR / "corpus"

# Étape 1 — métadonnées
METADATA_DIR = DATA_DIR / "metadata"
METADATA_CSV = METADATA_DIR / "metadata_detailed.csv"
METADATA_ERRORS_LOG = METADATA_DIR / "extraction_errors.log"
GENRE_MAPPING_CSV = DATA_DIR / "genre_macro_mapping.csv"   # à déposer à la main

# Étape 2 — corpus nettoyé (directement dans corpus/, pas de sous-dossier
# dédié : c'est la donnée centrale du projet)
CORPUS_DIR = DATA_DIR
BY_WORK_DIR = CORPUS_DIR / "by_work"       # <période>/<macro_genre>/<œuvre>.txt
CLEAN_DIR = CORPUS_DIR / "clean"           # <période>.txt (toutes les œuvres de la période)
MANIFEST_CSV = CORPUS_DIR / "manifest.csv"

# Filtre bruit OCR (en aval) — denylist à curer à la main, voir le
# diagnostic intégré à 02_prepare_corpus.py (tag_leakage_candidates.csv)
# pour générer des candidats
NOISE_DENYLIST_CSV = DATA_DIR / "noise_denylist.csv"

# Liste des mots conceptuels (degré de centralité) — produite par
# preparation_corpus/02b_centrality_degree.py à partir du corpus traité
CENTRALITY_DIR = DATA_DIR / "centrality"
CENTRALITY_PATH = Path(os.environ.get(
    "PIPELINE_CENTRALITY_PATH",
    str(CENTRALITY_DIR / "centrality_degree.csv")))
REJECTED_WORDS_CSV = CENTRALITY_DIR / "rejected_words.csv"   # mots écartés + raison (à relire)
KEEP_WORDS_TXT = CENTRALITY_DIR / "keep_words.txt"           # à la main : mots à garder malgré le filtre

# Lexique Lefff (wheel pip `spacy-lefff`, à copier ici une fois :
#   pip download spacy-lefff --no-deps -d <dossier>) ou lefff-3.4.mlex
LEFFF_PATH = Path(os.environ.get(
    "PIPELINE_LEFFF_PATH",
    str(DATA_DIR / "lemma" / "spacy_lefff-0.5.1-py3-none-any.whl")))

# Étape 3 — table d'équivalence des mots conceptuels (lemmatisation ciblée)
LEMMA_DIR = DATA_DIR / "lemma"
LEMMA_LOOKUP_CSV = LEMMA_DIR / "lemma_lookup.csv"          # table variant,canonical chargée en aval (dérivée de lemma_variants.csv)

# ==============================================================================
# PARTIE II — PIPELINE DIACHRONIQUE (scripts dans pipeline_principale/)
# ==============================================================================
# Mêmes principes que la Partie I : les sorties restent dans le dossier de
# données partagé (corpus/), pas dans pipeline_principale/ (réservé aux
# scripts) — un sous-dossier par étape.

MODELS_YAO_DIR = DATA_DIR / "models_yao"            # étape 1 — step1_yao_bootstrap.py
DRIFT_DIR = DATA_DIR / "drift_analysis"              # étape 2 — step2_drift_detection.py
LOCAL_ANCHORS_DIR = DATA_DIR / "local_anchors"       # étape 2bis — step2bis_local_anchors.py
MODELS_FREE_DIR = DATA_DIR / "models_free"           # étape 3 — step3_free_training.py

# étape 3.2 — step3.2_train_genre_oeuvre.py (continuation du modèle libre décennie,
# en cascade, niveau genre puis niveau œuvre)
MODELS_FREE_GENRE_DIR = DATA_DIR / "models_free_genre"
MODELS_FREE_OEUVRE_DIR = DATA_DIR / "models_free_oeuvre"

MODELS_ALIGNED_DIR = DATA_DIR / "models_aligned"     # étape 4 — step4_alignment.py

# étape 4.2 — step4.2_genre_oeuvre_alignment.py (alignement Procrustes des
# modèles genre/œuvre vers l'espace décennie de step4_alignment.py, pour la
# comparaison inter-décennies à ces granularités)
MODELS_ALIGNED_GENRE_OEUVRE_DIR = DATA_DIR / "models_aligned_genre_oeuvre"

# Mots CIBLES des niveaux genre/œuvre (step4.2 : alignement ; step5 : comptes et rapports) :
#   "all"         = tout le vocabulaire partagé (mots stables inclus) — nécessaire pour étudier les mots centraux stables
#   "non_stables" = vocabulaire partagé − mots stables (ancien comportement, ~5 900 mots)
# Les mots stables servent au socle d'alignement : leur drift reste donc bas par construction (à interpréter comme tel).
# Changer cette valeur impose de refaire 4.2 (genre/œuvre) puis step5 --level counts, genre, oeuvre.
GENRE_OEUVRE_TARGETS = "all"

# étape 5 — step5_drift_measure.py (rapports de dérive décennie / genre / œuvre)
DRIFT_RESULTS_DIR = DATA_DIR / "drift_results"

# branche BERT — bert1_finetune_models.py puis calcul des prototypes décennie
BERT_FINETUNE_DIR = DATA_DIR / "bert_finetuning"       # modèles fine-tunés, corpus phrase-par-ligne, logs
BERT_PROTOTYPES_DIR = DATA_DIR / "bert_prototypes"     # <modèle>/<période>/decade.npz (étape suivante)

# ==============================================================================
# PÉRIODES DU PROJET
# ==============================================================================
# Bornes [début, fin[ sauf la dernière, incluse des deux côtés.
# Coupure volontaire en 1789 (Révolution française).

PERIOD_BOUNDS = [
    (1700, 1710), (1710, 1720), (1720, 1730), (1730, 1740), (1740, 1750),
    (1750, 1760), (1760, 1770), (1770, 1780), (1780, 1789), (1789, 1802),
]
PERIODS = [f"{a}-{b}" for a, b in PERIOD_BOUNDS]


def get_period(year: int):
    """Retourne la période '<début>-<fin>' pour une année donnée, ou None
    si l'année tombe hors de toutes les périodes du projet."""
    if year is None:
        return None
    for a, b in PERIOD_BOUNDS:
        if a == 1789:  # dernière période : bornes incluses des deux côtés
            if a <= year <= b:
                return f"{a}-{b}"
        else:
            if a <= year < b:
                return f"{a}-{b}"
    return None


# ==============================================================================
# CONSTANTES COMMUNES
# ==============================================================================

WORDS_PER_LINE = 50   # mise en forme des fichiers texte (lisibilité uniquement)

GENRE_VIDE_FOLDER = "GENRE_VIDE"
GENRE_PLACEHOLDER_VALUES = {"not_known", "unknown", "n/a", "na", ""}
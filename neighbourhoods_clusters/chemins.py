"""
CHEMINS DU PROJET cluster_devolution
======================================================================
Fichier unique des emplacements, à placer à la racine du projet :
    /data/corpora/mdejurquet/cluster_devolution/chemins.py
Les scripts (pipeline_principale/, pre_traitement/) le trouvent dans leur
dossier parent.

Règle d'isolement :
  - l'ancien projet (Simplified_pipeline_ahead_of_their_time) est en
    LECTURE SEULE : on y lit les modèles, le vocabulaire, le Lefff et la
    table des variantes, rien d'autre ;
  - toute écriture se fait dans le nouveau projet. verifier_ecriture()
    arrête le script si un dossier de sortie se trouve dans l'ancien projet.

Ce fichier remplace l'import de config.py (celui de l'ancien projet) dans
les scripts du nouveau projet.
"""

from pathlib import Path

# ==============================================================================
# ANCIEN PROJET — LECTURE SEULE
# ==============================================================================

OLD_ROOT = Path("/data/corpora/mdejurquet/Simplified_pipeline_ahead_of_their_time")
OLD_CORPUS = OLD_ROOT / "corpus"

MODELS_FREE_DIR = OLD_CORPUS / "models_free"
MODEL_FREE_PATTERN = "model_free_{period}.bin"
SHARED_VOCAB = MODELS_FREE_DIR / "shared_vocabulary_free.txt"        # 9 672 mots communs
LEFFF_WHEEL = OLD_CORPUS / "lemma" / "spacy_lefff-0.5.1-py3-none-any.whl"
LEMMA_VARIANTS = OLD_CORPUS / "lemma" / "lemma_variants.csv"

# Code et textes d'entraînement de l'ancien projet (lus, jamais modifiés)
OLD_CODE_DIRS = [OLD_ROOT, OLD_ROOT / "pipeline_principale"]   # config.py, corpus_common.py
OLD_MANIFEST = OLD_CORPUS / "manifest.csv"

PERIODS = [
    "1700-1710", "1710-1720", "1720-1730", "1730-1740", "1740-1750",
    "1750-1760", "1760-1770", "1770-1780", "1780-1789", "1789-1802",
]

# ==============================================================================
# NOUVEAU PROJET — TOUTES LES ÉCRITURES
# ==============================================================================

NEW_ROOT = Path("/data/corpora/mdejurquet/cluster_devolution")
NEW_CORPUS = NEW_ROOT / "corpus"

# Organisation de corpus/ :
#   studied_word/                      périmètre des mots étudiés (prétraitement)
#   graphe_voisins/                    socle commun à toutes les méthodes (step_c1)
#       vocab_complet/                 diagnostic sur les 9 672 mots (référence)
#       mots_etudies/                  diagnostic sur la liste propre
#   methode_entourage_direct/k<K>/     step_h1
#   methode_pagerank_personnalise/     (à venir)
#   methode_cpm/                       (à venir)
#   methode_champs_deux_temps/         (à venir)
#   test_bruit_entrainement/           step_t1 (modèles), step_t2 (mesures)
#   modele_bert_finetune/              fine-tuning BERT (pipeline_2/step1_finetune_bert.py)
#   graphe_voisins_bert/<modèle>/<jeu>_s<k>/   voisins BERT (step_b2), même format
#                                      que graphe_voisins/mots_etudies/
# Les scripts sont dans pipeline_principale/ et pre_traitement/ ; ce fichier
# reste à la racine du projet.

# Prétraitement
STUDIED_WORD_DIR = NEW_CORPUS / "studied_word"
STUDIED_WORDS = STUDIED_WORD_DIR / "studied_words.txt"               # liste propre

# Graphe de voisins (socle commun)
GRAPHE_DIR = NEW_CORPUS / "graphe_voisins"
DIAG_FULL_DIR = GRAPHE_DIR / "vocab_complet"               # diagnostic sur les 9 672 mots
DIAG_DIR = GRAPHE_DIR / "mots_etudies"                     # diagnostic sur la liste propre
KOCC_FULL = DIAG_FULL_DIR / "k_occurrence.csv"             # lu par le prétraitement

# Méthodes (un dossier par méthode, un sous-dossier par réglage)
ENTOURAGE_DIR = NEW_CORPUS / "methode_entourage_direct"
PAGERANK_DIR = NEW_CORPUS / "methode_pagerank_personnalise"
CPM_DIR = NEW_CORPUS / "methode_cpm"
CHAMPS_DIR = NEW_CORPUS / "methode_champs_deux_temps"

# Tests de bruit d'entraînement (step_t1, step_t2)
TEST_BRUIT_DIR = NEW_CORPUS / "test_bruit_entrainement"

# BERT
BERT_FINETUNE_DIR = NEW_CORPUS / "modele_bert_finetune"    # <jeu>/s<k>/<modèle>/<période>/
BERT_SELECTION = BERT_FINETUNE_DIR / "selection_oeuvres.csv"
BERT_CACHE_SEGMENTS = BERT_FINETUNE_DIR / "cache_segments"  # <période>.jsonl : {"f", "s"}
GRAPHE_BERT_DIR = NEW_CORPUS / "graphe_voisins_bert"         # <modèle>/<jeu>_s<k>/ (step_b2)


def verifier_ecriture(path: Path) -> Path:
    """Arrête le script si `path` est dans l'ancien projet."""
    p = Path(path).resolve()
    old = OLD_ROOT.resolve()
    if p == old or old in p.parents:
        raise SystemExit(
            f"ÉCRITURE REFUSÉE dans l'ancien projet : {p}\n"
            f"L'ancien projet ({old}) est en lecture seule : écrire dans {NEW_ROOT}.")
    return p
"""
MODULE PARTAGÉ — Chargement, lemmatisation ciblée et segmentation harmonisée
=============================================================================
Utilisé identiquement par step1_yao_bootstrap.py et step3_free_training.py
pour garantir que les modèles Yao et libre s'entraînent sur EXACTEMENT
le même texte, découpé de la même façon.

Chemins alignés sur la Partie I (config.py du pipeline simplifié) :
  - corpus_clean_dir par défaut -> config.CLEAN_DIR   (corpus/clean/<période>.txt)
  - genre_dir / oeuvre_txt_path -> à construire par l'appelant depuis
    config.BY_WORK_DIR  (corpus/by_work/<période>/<macro_genre>/<œuvre>.txt)
Les noms d'anciens scripts mentionnés dans une version antérieure de ce
fichier (clean_corpus.py, organize_corpus_by_genre.py, dossier
"by_period_macrogenre_oeuvre/") correspondent, dans le pipeline simplifié
actuel, respectivement à 02_prepare_corpus.py (qui produit les deux
sorties — agrégat par période ET détail par œuvre — en un seul passage)
et à corpus/by_work/.

Avant harmonisation (historique, pour mémoire) :
  - step1 reparsait les .tei bruts avec sa propre extraction, blocs de 20 tokens
  - step3 lisait corpus_clean/<période>.txt (déjà nettoyé), blocs implicites
    de ~50 mots/ligne (juste pour la lisibilité du fichier, pas une vraie
    frontière), puis re-tokenisait avec un seuil de longueur de mot
    différent (≥2 caractères vs ≥3 pour step1)

Après harmonisation :
  - Source unique : corpus/clean/<période>.txt (le nettoyage TEI n'est fait
    qu'une fois, par 02_prepare_corpus.py — ni step1 ni step3 ne reparsent
    le TEI)
  - Le texte est relu comme un flux continu de tokens (les retours à la
    ligne de corpus/clean/*.txt ne sont qu'un artefact de formatage à 50
    mots/ligne pour la lisibilité du fichier ; ils sont ignorés ici, sans
    quoi on réintroduirait une frontière arbitraire supplémentaire)
  - Seuil de longueur de mot harmonisé : ≥3 caractères (auparavant divergent)
  - Découpage en blocs fixes de CHUNK_SIZE=60 tokens (auparavant 20 vs 50)

Lemmatisation ciblée (nouveau) :
  Les tokens sont désormais passés, après tokenisation et AVANT découpage
  en blocs, dans la table d'équivalence produite par 04_build_lemma_lookup.py
  et curée à la main (corpus/lemma/lemma_lookup.csv, chargée via
  lemma_common.py) : une variante connue (ex. "roy", "rois") est remplacée
  par sa forme canonique ("roi") avant d'être vue par Word2Vec, ce qui
  regroupe le signal distributionnel de ces variantes au lieu de le
  disperser entre plusieurs vecteurs distincts.

  Activé par défaut (apply_lemma=True) dans toutes les fonctions de
  chargement ci-dessous ; peut être désactivé explicitement
  (apply_lemma=False) pour comparer avec/sans lemmatisation. Si
  lemma_lookup.csv n'existe pas encore (table pas encore curée), la table
  chargée est vide : le comportement est alors identique à avant
  l'intégration (aucun regroupement), avec un avertissement affiché UNE
  SEULE fois (pas à chaque période/œuvre chargée).

  Limite à connaître : lemma_lookup.csv peut contenir des variantes de 2
  caractères (ex. "ri" -> "roi", issues du repli flou de
  04_build_lemma_lookup.py). RE_MOTS ci-dessous exige au moins
  MIN_WORD_LEN=3 caractères par token — un tel variant à 2 caractères
  n'est donc jamais produit par la tokenisation ici, et l'entrée
  correspondante dans lemma_lookup.csv reste inerte pour ce module (rien
  à corriger dans l'immédiat, juste à garder en tête si un mot court
  attendu en synonyme ne se regroupe pas).
"""

import re
import sys
from pathlib import Path

import config
import lemma_common

# ==============================================================================
# CONFIG PARTAGÉE
# ==============================================================================

CHUNK_SIZE = 60        # taille des segments d'entraînement Word2Vec (en tokens)
MIN_CHUNK_TOKENS = 5   # segments plus courts écartés (bruit / fin de fichier)
MIN_WORD_LEN = 3       # seuil de longueur de mot harmonisé (>2 caractères)

# Même alphabet que tei_cleaning_common.py / step1 / step3 (français + caractères
# historiques déjà normalisés en amont par 02_prepare_corpus.py : ſ→s, œ→oe,
# æ→ae, apostrophes typographiques→')
RE_MOTS = re.compile(rf"\b[a-zàâçéèêëîïôùûüÿœæ']{{{MIN_WORD_LEN},}}\b")

# Élisions collées : RE_MOTS garde l'apostrophe dans le mot (l'homme, qu'il,
# d'esprit). On retire le clitique élidé (l', d', qu', n', s', j', c', m', t',
# lorsqu', puisqu', jusqu'...) pour que « l'honneur » et « honneur » soient le
# MÊME mot pour Word2Vec, la lemmatisation et le calcul de centralité. Valable
# pour tous les mots, pas seulement ceux de la liste conceptuelle.
# Reste intact : aujourd'hui, quelqu'un, prud'homme (apostrophe interne
# qui ne suit pas un clitique d'une ou deux lettres ou qu-/lorsqu-...).
ELISION = re.compile(r"^(?:[a-zàâçéèêëîïôùûüÿ]{1,2}|qu|lorsqu|puisqu|jusqu|quoiqu|presqu)'")


def strip_elision(tokens) -> list:
    """Retire le clitique élidé des tokens à apostrophe (l'homme -> homme,
    qu'il -> il). Un résidu de moins de MIN_WORD_LEN lettres est supprimé
    (l'a -> a). Les apostrophes isolées en bord de mot sont retirées."""
    out = []
    for t in tokens:
        if "'" in t:
            t = ELISION.sub("", t, count=1).strip("'")
            if len(t) < MIN_WORD_LEN:
                continue
        out.append(t)
    return out


# ==============================================================================
# LEMMATISATION CIBLÉE — chargement paresseux, mis en cache pour tout le process
# ==============================================================================

_LEMMA_LOOKUP_CACHE = None
_LEMMA_WARNING_SHOWN = False


def get_lemma_lookup() -> dict:
    """Charge corpus/lemma/lemma_lookup.csv une seule fois, puis réutilise le
    même dict pour tous les appels suivants (évite de relire ce fichier à
    chaque période/genre/œuvre chargée — potentiellement des centaines
    d'appels dans un run step1/step3 complet). Fichier absent ou vide =
    dict vide, aucun regroupement (comportement identique à avant
    l'intégration de la lemmatisation), avec un avertissement affiché une
    seule fois plutôt qu'à chaque appel."""
    global _LEMMA_LOOKUP_CACHE, _LEMMA_WARNING_SHOWN
    if _LEMMA_LOOKUP_CACHE is None:
        _LEMMA_LOOKUP_CACHE = lemma_common.load_lemma_lookup(config.LEMMA_LOOKUP_CSV)
        if not _LEMMA_LOOKUP_CACHE and not _LEMMA_WARNING_SHOWN:
            print(f"[corpus_common] ATTENTION : {config.LEMMA_LOOKUP_CSV} introuvable ou "
                  f"vide — aucune lemmatisation appliquée (entraînement sur les formes "
                  f"brutes, comme avant l'intégration de l'étape 3).", file=sys.stderr)
            _LEMMA_WARNING_SHOWN = True
    return _LEMMA_LOOKUP_CACHE


def _tokenize(text: str, apply_lemma: bool) -> list:
    """Tokenise (RE_MOTS), retire les élisions collées (strip_elision), puis,
    si demandé, remplace chaque token par sa forme canonique via la table de
    lemmatisation ciblée."""
    tokens = strip_elision(RE_MOTS.findall(text))
    if apply_lemma:
        tokens = lemma_common.apply_lemma_lookup(tokens, get_lemma_lookup())
    return tokens


# ==============================================================================
# CHARGEMENT + SEGMENTATION — niveau période (décennie)
# ==============================================================================

def load_period_tokens(period: str, corpus_clean_dir: Path = None,
                        apply_lemma: bool = True) -> list:
    """
    Lit corpus/clean/<période>.txt (config.CLEAN_DIR par défaut si
    `corpus_clean_dir` n'est pas fourni) et retourne un flux continu de
    tokens, lemmatisés par défaut.

    Important : on ignore volontairement les retours à la ligne du fichier —
    ce ne sont que des coupures à 50 mots posées par 02_prepare_corpus.py
    pour la lisibilité, pas des frontières syntaxiques. Les reconstituer en
    un seul flux avant de re-segmenter en blocs de CHUNK_SIZE évite
    d'empiler deux découpages arbitraires différents l'un sur l'autre.
    """
    corpus_clean_dir = Path(corpus_clean_dir) if corpus_clean_dir is not None else config.CLEAN_DIR
    txt_path = corpus_clean_dir / f"{period}.txt"
    if not txt_path.exists():
        raise FileNotFoundError(f"Corpus introuvable : {txt_path}")

    text = txt_path.read_text(encoding="utf-8")
    return _tokenize(text, apply_lemma)


def chunk_tokens(tokens: list, chunk_size: int = CHUNK_SIZE,
                  min_tokens: int = MIN_CHUNK_TOKENS) -> list:
    """
    Découpe une liste de tokens en blocs fixes de `chunk_size`.
    Le dernier bloc, s'il est plus court que `min_tokens`, est écarté
    (évite un fragment résiduel trop court pour apporter un contexte utile
    à Word2Vec avec window=8).
    """
    segments = [tokens[i:i + chunk_size] for i in range(0, len(tokens), chunk_size)]
    return [s for s in segments if len(s) >= min_tokens]


def load_period_corpus(period: str, corpus_clean_dir: Path = None,
                        chunk_size: int = CHUNK_SIZE,
                        min_tokens: int = MIN_CHUNK_TOKENS,
                        apply_lemma: bool = True) -> list:
    """
    Fonction unique appelée par step1 ET step3 — garantit un texte et un
    découpage strictement identiques entre les deux pipelines.

    Retourne une liste de segments (chaque segment = liste de tokens),
    prête à être passée directement à Word2Vec(sentences=...).
    """
    tokens = load_period_tokens(period, corpus_clean_dir, apply_lemma=apply_lemma)
    return chunk_tokens(tokens, chunk_size, min_tokens)


# ==============================================================================
# SEGMENTATION PAR FENÊTRE GLISSANTE — réservée au niveau ŒUVRE
# ==============================================================================
# Sur un texte court (une seule œuvre), le découpage fixe non chevauchant
# (chunk_tokens ci-dessus) limite fortement le nombre de segments disponibles
# — chaque mot n'apparaît que dans un seul contexte d'entraînement. La fenêtre
# glissante fait chevaucher les segments (pas < taille de fenêtre), ce qui
# démultiplie le nombre d'exemples d'entraînement générés à partir du même
# texte, sans dupliquer le texte source lui-même. N'est PAS utilisée aux
# niveaux décennie/genre, pour ne pas s'écarter du découpage harmonisé qui
# garantit la comparabilité entre eux.

SLIDING_WINDOW_SIZE = 60   # même taille de segment que le découpage fixe
SLIDING_STRIDE = 20        # pas d'avancement — chevauchement de 40 tokens (60-20)


def chunk_tokens_sliding(tokens: list, window: int = SLIDING_WINDOW_SIZE,
                          stride: int = SLIDING_STRIDE,
                          min_tokens: int = MIN_CHUNK_TOKENS) -> list:
    """
    Découpe une liste de tokens en segments chevauchants de taille `window`,
    avancés de `stride` tokens à chaque pas (stride < window => chevauchement).

    Exemple avec window=60, stride=20 : segment 1 = tokens[0:60],
    segment 2 = tokens[20:80], segment 3 = tokens[40:100], etc. —
    chaque mot apparaît dans jusqu'à 3 segments différents (60/20),
    avec des voisinages légèrement différents à chaque fois.
    """
    if len(tokens) <= window:
        # Texte plus court que la fenêtre : un seul segment, tel quel
        return [tokens] if len(tokens) >= min_tokens else []

    segments = []
    for i in range(0, len(tokens) - min_tokens + 1, stride):
        seg = tokens[i:i + window]
        if len(seg) >= min_tokens:
            segments.append(seg)
    return segments


def load_oeuvre_corpus(oeuvre_txt_path: Path,
                        window: int = SLIDING_WINDOW_SIZE,
                        stride: int = SLIDING_STRIDE,
                        min_tokens: int = MIN_CHUNK_TOKENS,
                        apply_lemma: bool = True) -> list:
    """
    Charge le fichier texte nettoyé d'une œuvre unique (produit par
    02_prepare_corpus.py, sous config.BY_WORK_DIR/<période>/<macro_genre>/)
    et le segmente en fenêtre glissante.
    """
    oeuvre_txt_path = Path(oeuvre_txt_path)
    if not oeuvre_txt_path.exists():
        raise FileNotFoundError(f"Fichier œuvre introuvable : {oeuvre_txt_path}")
    text = oeuvre_txt_path.read_text(encoding="utf-8")
    tokens = _tokenize(text, apply_lemma)
    return chunk_tokens_sliding(tokens, window, stride, min_tokens)


# ==============================================================================
# CHARGEMENT NIVEAU GENRE — concaténation des œuvres, découpage fixe standard
# (même logique que le niveau décennie : pas de fenêtre glissante ici, le
# corpus d'un genre est déjà nettement plus volumineux qu'une œuvre seule)
# ==============================================================================

def load_genre_corpus(genre_dir: Path, chunk_size: int = CHUNK_SIZE,
                       min_tokens: int = MIN_CHUNK_TOKENS,
                       apply_lemma: bool = True) -> list:
    """
    Charge et concatène tous les fichiers .txt d'un dossier
    config.BY_WORK_DIR/<période>/<macro_genre>/, puis segmente en blocs
    fixes (même découpage que load_period_corpus).
    """
    genre_dir = Path(genre_dir)
    if not genre_dir.exists():
        raise FileNotFoundError(f"Dossier genre introuvable : {genre_dir}")

    all_tokens = []
    for txt_path in sorted(genre_dir.glob("*.txt")):
        text = txt_path.read_text(encoding="utf-8")
        all_tokens.extend(_tokenize(text, apply_lemma))

    return chunk_tokens(all_tokens, chunk_size, min_tokens)
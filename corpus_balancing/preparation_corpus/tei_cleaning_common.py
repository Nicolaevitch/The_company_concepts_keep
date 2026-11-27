"""
NETTOYAGE TEI — module commun à 02_prepare_corpus.py
======================================================
Reprend telle quelle la logique d'extraction/nettoyage utilisée dans
l'ancienne pipeline (organize_corpus_by_genre.py + clean_corpus.py),
qui reposait toutes deux sur ce même module.

⚠️ Ce module reste VOLONTAIREMENT distinct de corpus_common.py (utilisé
plus loin par step1/step3, hors du périmètre de cette phase de
simplification) : seuil minimal de longueur des mots différent (2 ici,
contre 3 dans corpus_common.py), et vocation différente (extraction +
nettoyage brut d'un fichier TEI individuel, contre chargement/segmentation
d'un corpus déjà nettoyé pour l'entraînement). Ne pas fusionner les deux
sans revalider tous les résultats déjà produits par la pipeline
d'entraînement.
"""

import html
import re
from pathlib import Path
from xml.etree import ElementTree as ET

# ==============================================================================
# EXTRACTION XML
# ==============================================================================

# Éléments TEI qui ne font pas partie du texte courant et sont une source
# connue de bruit (notes de bas de page, en-têtes courants/réclames,
# sauts de page/colonne, lacunes, jalons éditoriaux). On les retire
# ENTIÈREMENT (balise + contenu) avant d'en extraire le texte, aussi bien
# côté parsing XML que côté repli regex — c'est ce qui produit le plus
# souvent des fragments du type "ij", "iij" (réclames/folios) qui se
# retrouvent ensuite comme bruit dans le vocabulaire.
NOISE_ELEMENTS = {"note", "fw", "pb", "cb", "gap", "milestone"}


def localname(tag: str) -> str:
    """Retire le namespace éventuel d'un tag XML ('{ns}body' -> 'body')."""
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def strip_noise_elements(root):
    """Retire in-place, du sous-arbre `root`, tous les éléments dont le nom
    local est dans NOISE_ELEMENTS (balise + contenu + queue conservée pour
    ne pas recoller deux mots)."""
    for parent in root.iter():
        for child in list(parent):
            if localname(child.tag) in NOISE_ELEMENTS:
                # On garde le texte qui suivait la balise (child.tail),
                # rattaché au parent, pour ne pas souder deux mots entre
                # eux en supprimant l'élément.
                idx = list(parent).index(child)
                tail = child.tail
                parent.remove(child)
                if tail:
                    if idx == 0:
                        parent.text = (parent.text or "") + tail
                    else:
                        prev = list(parent)[idx - 1]
                        prev.tail = (prev.tail or "") + tail
    return root


def sanitize_entities(raw: str) -> str:
    """Neutralise les entités XML non standard (fréquentes dans les TEI
    historiques mal formés) en les remplaçant par un espace, pour permettre
    au parseur XML de ne pas planter sur tout le fichier à cause d'une
    seule entité inconnue."""
    return re.sub(r"&(?!amp;|lt;|gt;|quot;|apos;|#\d+;|#x[0-9a-fA-F]+;)\w+;", " ", raw)


# --- Repli regex : nettoyage préalable avant le strip générique de balises ---

RE_XML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
RE_CDATA = re.compile(r"<!\[CDATA\[.*?\]\]>", re.DOTALL)
RE_PI = re.compile(r"<\?.*?\?>", re.DOTALL)
RE_DOCTYPE = re.compile(r"<!DOCTYPE.*?>", re.DOTALL | re.IGNORECASE)
# Blocs d'éléments bruit (note/fw/pb/cb/gap/milestone), formes
# auto-fermantes (<pb .../>) et paires ouvrante/fermante, une alternative
# par nom d'élément (regex générée dynamiquement depuis NOISE_ELEMENTS).
RE_NOISE_BLOCKS = re.compile(
    "|".join(
        rf"<(?:\w+:)?{name}\b[^>]*/>"
        rf"|<(?:\w+:)?{name}\b[^>]*>.*?</(?:\w+:)?{name}\s*>"
        for name in NOISE_ELEMENTS
    ),
    re.DOTALL | re.IGNORECASE,
)


def strip_noise_markup(raw: str) -> str:
    """Nettoyage préalable du texte brut, appliqué avant tout strip
    générique de balises dans le repli regex : commentaires XML, CDATA,
    instructions de traitement, DOCTYPE, puis les blocs d'éléments bruit
    (note/fw/pb/cb/gap/milestone) entiers."""
    text = RE_XML_COMMENT.sub(" ", raw)
    text = RE_CDATA.sub(" ", text)
    text = RE_PI.sub(" ", text)
    text = RE_DOCTYPE.sub(" ", text)
    text = RE_NOISE_BLOCKS.sub(" ", text)
    return text


def extract_body_text(path: Path):
    """Extrait le texte du <body> d'un fichier TEI, avec repli en cascade
    si le parsing XML échoue. Retourne (texte, méthode). Les éléments de
    bruit (notes, réclames, sauts de page/colonne, lacunes, jalons) sont
    retirés avant extraction du texte, quelle que soit la méthode."""
    raw = path.read_text(encoding="utf-8", errors="replace")

    # Tentative 1 : parsing XML complet
    try:
        root = ET.fromstring(raw)
        for elem in root.iter():
            if localname(elem.tag) == "body":
                strip_noise_elements(elem)
                text = "".join(elem.itertext())
                if text.strip():
                    return text, "xml_body"
    except ET.ParseError:
        pass

    # Tentative 2 : parsing XML après neutralisation des entités invalides
    try:
        root = ET.fromstring(sanitize_entities(raw))
        for elem in root.iter():
            if localname(elem.tag) == "body":
                strip_noise_elements(elem)
                text = "".join(elem.itertext())
                if text.strip():
                    return text, "xml_no_header"
    except ET.ParseError:
        pass

    # Tentative 3 : extraction du fragment <body>...</body> par regex, puis
    # parsing XML de ce seul fragment (contourne des erreurs situées
    # ailleurs dans le document, hors du <body>)
    m = re.search(r"<(?:\w+:)?body[^>]*>(.*)</(?:\w+:)?body>", raw, re.DOTALL | re.IGNORECASE)
    if m:
        fragment = sanitize_entities(m.group(1))
        try:
            wrapped = f"<root>{fragment}</root>"
            root = ET.fromstring(wrapped)
            strip_noise_elements(root)
            text = "".join(root.itertext())
            if text.strip():
                return text, "fragment_body"
        except ET.ParseError:
            # Tentative 4 : repli brutal — on nettoie d'abord les blocs
            # bruit et le XML non pertinent (commentaires/CDATA/PI), PUIS
            # on strippe le reste des balises par regex.
            cleaned_fragment = strip_noise_markup(fragment)
            text = re.sub(r"<[^>]+>", " ", cleaned_fragment)
            text = html.unescape(text)
            if text.strip():
                return text, "regex_fallback"

    return "", "echec"


# ==============================================================================
# NETTOYAGE DU TEXTE
# ==============================================================================

RE_PONCTUATION = re.compile(r"[^\w\sàâäéèêëïîôöùûüÿçœæ'-]", re.UNICODE)
RE_ESPACES = re.compile(r"\s+")
RE_MOTS = re.compile(r"\b[a-zàâäéèêëïîôöùûüÿçœæ'-]{2,}\b", re.UNICODE)

# ------------------------------------------------------------------------
# Filet de sécurité anti-balises résiduelles — liste FIXE, pas heuristique
# ------------------------------------------------------------------------
# Version initiale (r"<[^>]+>"), corrigée après diagnostic sur le corpus
# réel : elle supprimait TOUT ce qui se trouvait entre un "<" et le premier
# ">" suivant, quelle que soit la distance. Dans un corpus océrisé, un
# simple "<" isolé (bruit OCR, ou notation éditoriale du type
# "<...texte restitué...>") peut se trouver à des dizaines de mots d'un
# ">" tout aussi isolé et sans rapport — l'ancien regex avalait alors TOUTE
# la phrase entre les deux comme si c'était une balise. Constaté sur le
# corpus réel : une baisse uniforme d'environ 14% sur TOUS les mots
# courants ("de", "la", "le"...), pas seulement sur les noms de balise —
# signe que du vrai texte était perdu en plus du bruit.
#
# Deuxième version, encore trop permissive (toute suite "<lettre...>" de
# moins de 80 caractères) : réduit le risque sans l'éliminer.
#
# Version retenue : une liste FIXE et explicite des noms de balise
# TEI/HTML réellement attendus dans ce corpus (reprise du script de
# référence fourni pour 03_diagnose_noise_candidates.py, complétée des
# éléments TEI P5 courants dans une édition de texte du 18e siècle). Seule
# une suite "<" / "</" + un de CES noms exacts + ">" est supprimée ; tout
# le reste (chevrons isolés, inégalités mathématiques, bruit OCR) est
# laissé intact et traité plus loin comme une ponctuation ordinaire, sans
# jamais pouvoir avaler du texte entre deux chevrons sans rapport. Cette
# liste n'a pas besoin d'être exhaustive pour être sûre : un nom de balise
# non couvert ici ressort tel quel comme mot dans le vocabulaire (visible
# et corrigible via 03_diagnose_noise_candidates.py / noise_denylist.csv),
# alors qu'une liste trop large ne risque plus jamais d'avaler du texte.
KNOWN_TEI_HTML_TAGS = {
    # Structure du document
    "xml", "tei", "teiheader", "teicorpus", "text", "body", "front", "back",
    "filedesc", "titlestmt", "sourcedesc", "encodingdesc", "profiledesc",
    "revisiondesc", "modernfiledesc", "publicationstmt", "notesstmt",
    "textclass", "keywords", "term", "change", "respstmt", "resp",
    # Divisions et paragraphes
    "div", "div1", "div2", "div3", "p", "s", "w", "l", "lg", "ab",
    "titlepage", "doctitle", "docauthor", "argument", "epigraph", "byline",
    "closer", "opener", "salute", "signed", "dateline", "postscript",
    "trailer",
    # Théâtre / dialogue
    "sp", "speaker", "stage", "said", "castlist", "castitem", "role",
    "roledesc",
    # Titres, en-têtes, notes
    "title", "head", "note", "fw", "pb", "cb", "lb", "gap", "milestone",
    "anchor",
    # Mise en forme / inline
    "hi", "emph", "foreign", "seg", "span", "quote", "q", "cit",
    # Références et entités nommées
    "ref", "ptr", "xref", "name", "persname", "placename", "date", "num",
    "measure", "idno", "author", "editor", "publisher", "pubplace",
    "extent", "availability",
    # Corrections / incertitudes éditoriales
    "add", "del", "corr", "sic", "reg", "orig", "unclear", "supplied",
    "choice",
    # Listes, tableaux, figures, bibliographie
    "list", "item", "row", "cell", "table", "figure", "figdesc", "graphic",
    "bibl", "biblstruct",
    # Bruit HTML générique parfois trouvé dans ce corpus
    "br", "nbsp", "doc",
}

# Parmi les noms ci-dessus, ceux qui sont AUSSI de vrais mots français
# courants (ex. "note", "figure", "table") : à traiter différemment
# lorsqu'ils apparaissent comme mot NU (sans chevrons) dans le vocabulaire
# déjà nettoyé — voir tag_leakage_candidates() plus bas. Ça ne change RIEN
# au comportement de RE_RESIDUAL_TAG ci-dessous : un "<figure>" avec de
# vrais chevrons est toujours une balise, jamais le mot français "figure"
# isolé, donc il est retiré comme les autres, sans distinction de niveau.
TAG_LEAKAGE_AMBIGUOUS = {"note", "item", "figure", "table", "cell", "stage"}
assert TAG_LEAKAGE_AMBIGUOUS <= KNOWN_TEI_HTML_TAGS, (
    "TAG_LEAKAGE_AMBIGUOUS doit être un sous-ensemble de KNOWN_TEI_HTML_TAGS "
    "(un seul et même référentiel de noms de balise pour tout le module)"
)

RE_RESIDUAL_TAG = re.compile(
    r"</?(?:" + "|".join(sorted(KNOWN_TEI_HTML_TAGS, key=len, reverse=True)) + r")\b[^<>]{0,150}>",
    re.IGNORECASE,
)


def clean_text(text: str) -> str:
    """Nettoyage standard : dé-échappement HTML, filet de sécurité anti-
    balises résiduelles, normalisation des caractères historiques (ſ,
    ligatures, apostrophes/guillemets typographiques), minuscules,
    suppression de la ponctuation restante, normalisation des espaces.

    L'ordre des deux premières étapes est important : `html.unescape()`
    DOIT passer avant le strip de balises résiduelles, sinon une balise
    échappée comme "&lt;hi&gt;important&lt;/hi&gt;" (qui n'a pas encore
    l'air d'une balise au moment où extract_body_text() a fait son propre
    nettoyage) est décodée en balise littérale "<hi>important</hi>" TROP
    TARD, après que le strip de balises soit déjà passé — elle traverse
    alors tout le reste du nettoyage telle quelle, et RE_PONCTUATION finit
    par ne retirer que les chevrons "<" ">", laissant le nom de balise
    "hi" comme un faux mot isolé. En passant le strip de balises ICI,
    après le unescape, on attrape ce cas quelle que soit la méthode
    d'extraction qui a produit le texte (xml_body, regex_fallback, etc.).

    Voir RE_RESIDUAL_TAG ci-dessus pour la deuxième moitié du correctif :
    ce strip ne doit matcher que de VRAIES balises, pas n'importe quel
    texte entre deux chevrons isolés sans rapport entre eux."""
    text = html.unescape(text)
    text = RE_RESIDUAL_TAG.sub(" ", text)
    text = text.lower()

    # Caractères historiques / typographiques
    text = text.replace("ſ", "s")
    text = text.replace("’", "'").replace("‘", "'")
    text = text.replace("«", " ").replace("»", " ")
    text = text.replace("“", '"').replace("”", '"')

    text = RE_PONCTUATION.sub(" ", text)
    text = RE_ESPACES.sub(" ", text).strip()
    return text


def format_lines(text: str, words_per_line: int = 50) -> str:
    """Reformate un texte nettoyé en lignes de N mots, pour la lisibilité
    des fichiers de sortie (n'affecte pas le contenu, purement cosmétique)."""
    words = text.split()
    lines = []
    for i in range(0, len(words), words_per_line):
        lines.append(" ".join(words[i:i + words_per_line]))
    return "\n".join(lines)


def count_words(text: str) -> int:
    return len(RE_MOTS.findall(text))


# ==============================================================================
# FILTRE DE BRUIT OCR (EN AVAL)
# ==============================================================================
# Repérage de tokens dont la FORME est suspecte (probables artefacts OCR :
# réclames/folios mal reconnus, fragments de chiffres romains, run de
# lettres identiques...). Ce filtre ne fait que SIGNALER des candidats
# (voir 03_diagnose_noise_candidates.py) — il ne retire jamais un mot
# automatiquement du corpus, pour éviter de supprimer par erreur de vrais
# mots français courts (ex. "mil", "il", "ci"). La suppression effective ne
# se fait que via une denylist relue à la main (comme genre_macro_mapping.csv).

RE_REPEATED_CHAR = re.compile(r"(.)\1{2,}")          # ex. "aaa", "lll"
RE_ROMAN_LIKE = re.compile(r"^[ivxlcdm]+$")           # composé UNIQUEMENT de lettres-chiffres romains


def is_probably_noise_shape(word: str, min_length: int = 3, max_length: int = 5) -> bool:
    """Heuristique de FORME (pas de fréquence) pour repérer les candidats
    bruit typiques trouvés dans ce corpus (ex. 'iic', 'ilt', 'irr') :
    mots courts composés uniquement de lettres appartenant à l'alphabet
    des chiffres romains (i, v, x, l, c, d, m), ou contenant un run de 3+
    caractères identiques. Bornée à [min_length, max_length] : au-delà,
    la coïncidence avec l'alphabet romain devient trop rare pour être un
    vrai signal (et on ne veut pas flaguer de vrais mots longs)."""
    w = word.lower()
    if not (min_length <= len(w) <= max_length):
        return False
    if RE_REPEATED_CHAR.search(w):
        return True
    if RE_ROMAN_LIKE.match(w):
        return True
    return False


def load_noise_denylist(path: Path) -> set:
    """Charge une denylist de mots à retirer du corpus (un mot par ligne,
    ou colonne 'word' si CSV avec en-tête). Fichier à déposer/curer à la
    main, typiquement à partir du rapport de 03_diagnose_noise_candidates.py.
    Absent = denylist vide (aucun mot supprimé)."""
    if not path.exists():
        return set()

    words = set()
    with path.open("r", encoding="utf-8") as f:
        first_line = f.readline()
        f.seek(0)
        if "," in first_line and first_line.strip().lower().startswith("word"):
            import csv as _csv
            for row in _csv.DictReader(f):
                w = (row.get("word") or "").strip().lower()
                if w:
                    words.add(w)
        else:
            for line in f:
                w = line.strip().lower()
                if w and not w.startswith("#"):
                    words.add(w)
    return words


def remove_denylisted_tokens(text: str, denylist: set) -> tuple:
    """Retire du texte nettoyé tous les tokens présents dans `denylist`
    (comparaison exacte, insensible à la casse — le texte est déjà en
    minuscules à ce stade). Retourne (texte_filtré, nb_tokens_retirés)."""
    if not denylist:
        return text, 0
    words = text.split()
    kept = [w for w in words if w not in denylist]
    return " ".join(kept), len(words) - len(kept)


# ==============================================================================
# FUITES DE BALISAGE (noms de balise TEI/HTML retrouvés comme mots "nus")
# ==============================================================================
# Réutilise le MÊME référentiel que RE_RESIDUAL_TAG ci-dessus
# (KNOWN_TEI_HTML_TAGS / TAG_LEAKAGE_AMBIGUOUS) — un seul endroit où
# ajouter ou retirer un nom de balise, qui vaut à la fois pour le strip en
# amont (clean_text) et pour le diagnostic en aval
# (03_diagnose_noise_candidates.py). Si l'un de ces noms apparaît comme mot
# NU (sans chevrons) dans le vocabulaire déjà nettoyé, c'est très
# probablement une balise qui a "fui" quelque part (nom non couvert par
# RE_RESIDUAL_TAG au moment du nettoyage, ou perte des chevrons plus en
# amont dans la source), pas un vrai mot français — sauf pour les noms de
# TAG_LEAKAGE_AMBIGUOUS, qui sont AUSSI des mots français valides : à
# vérifier au cas par cas plutôt qu'à bannir aveuglément.

TAG_LEAKAGE_HIGH_CONFIDENCE = KNOWN_TEI_HTML_TAGS - TAG_LEAKAGE_AMBIGUOUS


def tag_leakage_candidates(vocab_counter) -> dict:
    """Prend un Counter {mot: fréquence} et retourne
    {mot: (fréquence, niveau_de_confiance)} pour les noms de balise connus
    réellement présents dans ce vocabulaire — quelle que soit leur longueur
    (contrairement à is_probably_noise_shape, pas de borne de longueur ici :
    on connaît déjà ces mots précisément, pas besoin de deviner)."""
    found = {}
    for word, count in vocab_counter.items():
        if word in TAG_LEAKAGE_HIGH_CONFIDENCE:
            found[word] = (count, "haute_confiance")
        elif word in TAG_LEAKAGE_AMBIGUOUS:
            found[word] = (count, "ambigu_vrai_mot_francais")
    return found
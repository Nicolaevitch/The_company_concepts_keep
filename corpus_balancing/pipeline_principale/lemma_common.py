"""
LEMMATISATION CIBLÉE — chargement de la table d'équivalence
===============================================================
Petit module de lecture, importé par corpus_common.py (Partie II — Étape 0)
pour regrouper les variantes orthographiques/flexionnelles d'un mot
conceptuel (ex. roi/roy/rois -> roi) avant la tokenisation passée à
Word2Vec. Peut aussi être réutilisé par d'autres scripts en aval (analyse
de dérive, voisinage sémantique) qui voudraient le même regroupement.

La table elle-même (corpus/lemma/lemma_lookup.csv) sera dérivée de
lemma_variants.csv (03_build_lemma_variants.py) par 04_build_lemma_lookup.py.

Ce module héberge aussi les outils Lefff partagés (lecture du lexique,
règles de graphies du 18e s., norm/skeleton) utilisés par
03_build_lemma_variants.py et 02.1_centrality_degree.py : un seul code.
"""

import csv
import re
import unicodedata
import zipfile
from collections import defaultdict
from pathlib import Path

MLEX_MEMBER = "spacy_lefff/data/lefff-3.4.mlex"


def load_lemma_lookup(csv_path: Path) -> dict:
    """Charge lemma_lookup.csv (colonnes : variant, canonical) en
    dict {variant_minuscule: canonical_minuscule}. Fichier absent =
    dict vide (aucun regroupement)."""
    lookup = {}
    if not csv_path.exists():
        return lookup
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            variant = (row.get("variant") or "").strip().lower()
            canonical = (row.get("canonical") or "").strip().lower()
            if variant and canonical:
                lookup[variant] = canonical
    return lookup


def apply_lemma_lookup(tokens, lookup: dict):
    """Remplace chaque token par son canonique s'il est dans `lookup`,
    sinon le laisse inchangé. `tokens` peut être une liste ou tout
    itérable de chaînes déjà en minuscules."""
    return [lookup.get(t, t) for t in tokens]


# ==============================================================================
# ÉTAPE 3 — LEFFF
# ==============================================================================

def read_lefff(path: Path, keep_np: bool = False):
    """Retourne (lemma_forms, form_lemmas, analyses).
    keep_np=False : noms propres (pos « np ») ignorés (lemmes de variantes) ;
    keep_np=True  : conservés (filtre de bruit : Voltaire, Paris sont des mots réels)."""
    if path.suffix in (".whl", ".zip"):
        lines = (l.decode("utf-8") for l in zipfile.ZipFile(path).open(MLEX_MEMBER))
    else:
        lines = open(path, encoding="utf-8")
    lemma_forms = defaultdict(set)
    form_lemmas = defaultdict(set)
    analyses = defaultdict(set)      # (forme, lemme) -> {(pos, morph)}
    for line in lines:
        if line.startswith("#"):
            continue
        p = line.rstrip("\n").split("\t")
        if len(p) < 3 or (p[1] == "np" and not keep_np):   # np = noms propres
            continue
        form, lemma = p[0].lower(), p[2].lower()
        if any(c in form + lemma for c in " _"):
            continue
        lemma_forms[lemma].add(form)
        form_lemmas[form].add(lemma)
        analyses[(form, lemma)].add((p[1], p[3] if len(p) > 3 else ""))
    return lemma_forms, form_lemmas, analyses


# ==============================================================================
# VALIDATION : un mot rangé par Pie sous un lemme est-il une vraie forme ?
# ==============================================================================
# Pie lemmatise aussi du bruit OCR (oit, use, eur -> avoir) et du latin
# (-> « @latin »). Un mot n'est « confirmé » que s'il est le lemme, une forme du
# Lefff, ou une graphie du 18e s. déduite d'une forme du Lefff par les règles
# ci-dessous. Accents et œ/oe sont ignorés pour la comparaison.

NOMINAL = {"nc", "adj", "np"}


def is_verbal(pos):
    return pos.startswith("v") or pos.startswith("aux")


def r_imparfait_oi(c, lemma, an):    # avait -> avoit, serait -> seroit
    if not any(is_verbal(p) and m[:1] in ("I", "C") for p, m in an):
        return []
    for a, b in (("aient", "oient"), ("ais", "ois"), ("ait", "oit")):
        if c.endswith(a):
            return [c[:-len(a)] + b]
    return []


def r_gentile_ois(c, lemma, an):     # français -> françois
    if not any(p in NOMINAL for p, _ in an):
        return []
    for suf in ("aises", "aise", "ais"):
        if c.endswith(suf):
            return [c[:-len(suf)] + "oi" + suf[2:]]
    return []


def r_ans_ens(c, lemma, an):         # enfants -> enfans, sentimens
    if any(p in NOMINAL for p, _ in an) and c.endswith(("ants", "ents")):
        return [c[:-2] + "s"]
    return []


def r_connoitre(c, lemma, an):       # connaître -> connoître, paraître -> paroître
    out = []
    if lemma.endswith(("connaître", "connaissance")):
        out.append(c.replace("connai", "connoi").replace("connaî", "connoî"))
    if lemma.endswith("paraître"):
        out.append(c.replace("parai", "paroi").replace("paraî", "paroî"))
    return [o for o in out if o != c]


def r_scavoir(c, lemma, an):         # savoir -> sçavoir, sait -> sçait
    if lemma in ("savoir", "savant", "savamment") and c.startswith("sav"):
        return ["sç" + c[1:]]
    if lemma == "savoir" and c.startswith(("sai", "sac", "su")):
        return ["sç" + c[1:]]
    return []


CIRC = {"â": "a", "ê": "e", "î": "i", "ô": "o", "û": "u"}


def r_circ_s(c, lemma, an):          # être -> estre, tête -> teste
    if not any(ch in CIRC for ch in c):
        return []
    return ["".join(CIRC[ch] + "s" if ch in CIRC else ch for ch in c)]


def r_oi_oy(c, lemma, an):           # roi -> roy, vrai -> vray, aient -> ayent
    out = []
    if "oi" in c:
        out.append(c.replace("oi", "oy"))
    if "oy" in c:
        out.append(c.replace("oy", "oi"))
    if c.endswith("ai"):
        out.append(c[:-2] + "ay")
    if c.endswith("aient"):
        out.append(c[:-5] + "ayent")
    return out


HIST_RULES = [r_imparfait_oi, r_gentile_ois, r_ans_ens, r_connoitre,
              r_scavoir, r_circ_s, r_oi_oy]


def historical_variants(form, lemma, an):
    cands = {form}
    for rule in HIST_RULES:
        for c in list(cands):
            cands.update(n for n in rule(c, lemma, an) if n)
    cands.discard(form)
    return cands


def norm(w):
    """Comparaison souple : sans accents, œ -> oe, æ -> ae."""
    w = w.replace("œ", "oe").replace("æ", "ae")
    return "".join(ch for ch in unicodedata.normalize("NFD", w)
                   if not unicodedata.combining(ch))


def skeleton(w):
    """Squelette pour repérer les graphies du 18e s. non couvertes par les
    règles : sans accents, y->i, oi->ai, consonnes doublées simplifiées, x/z
    final -> s, d final -> t. Plus permissif que norm() : sert seulement à
    classer un mot en « probable » (à relire), jamais en « confirmé »."""
    w = norm(w).replace("y", "i").replace("oi", "ai")
    w = re.sub(r"([bcdfgjklmnprstvz])\1+", r"\1", w)
    return re.sub(r"[xz]$", "s", re.sub(r"d$", "t", w))


def expected_forms(lemma, lemma_forms, form_lemmas, analyses):
    """Formes attendues (normalisées) d'un lemme : Lefff + graphies anciennes.
    Retourne (formes Lefff triées, formes attendues normalisées, squelettes)."""
    key = next((k for k in (lemma, lemma.replace("œ", "oe"))
                if k in lemma_forms), None)
    if key is None:
        lemmas = form_lemmas.get(lemma, set())
    else:
        lemmas = {key}
    forms = set().union(*(lemma_forms[l] for l in lemmas)) if lemmas else set()
    expected = set(forms)
    for l in lemmas:
        for f in lemma_forms[l]:
            expected |= historical_variants(f, l, analyses[(f, l)])
    expected.add(lemma)
    return sorted(forms), {norm(e) for e in expected}, {skeleton(e) for e in expected}



def skeleton_loose(w):
    """skeleton() + quelques graphies du 18e s. en plus (enfans/enfants,
    sçavoir/savoir, temps/tems, vowel+s+consonne : estre/être). Sert au filtre
    de bruit (02.1_centrality_degree.py) : plus on est permissif, moins on jette
    de vrais mots anciens."""
    w = norm(w).replace("y", "i").replace("oi", "ai")
    w = re.sub(r"^sc", "s", w)
    w = re.sub(r"([aeiou])s([bcdfgjklmnpqrtvz])", r"\1\2", w)      # estre -> etre
    w = re.sub(r"([bcdfgjklmnprstvz])\1+", r"\1", w)
    w = re.sub(r"nts$", "ns", w)
    w = re.sub(r"mps$", "ms", w)
    return re.sub(r"[xz]$", "s", re.sub(r"[dt]$", "t", w))


# ==============================================================================
# LISTES FAITES À LA MAIN (relues sur centrality_degree.csv, 2 633 mots)
# ==============================================================================
# Utilisées par 02.1_centrality_degree.py (bruit) et 03_build_lemma_variants.py
# (variantes + bruit). Pour ajouter un cas : une ligne dans le dictionnaire
# ou le texte ci-dessous, puis relancer le script concerné.

# variante -> lemme moderne. Prioritaire sur Pie ; le mot est « confirmé »
# (words_ok). variante == lemme = mot ÉPINGLÉ : jamais fusionné avec un autre
# (homographes que Pie rattache à tort : paris->pari, cens->cent...).
MANUAL_VARIANTS = {
    # --- temps / graphies à consonne ou voyelle ancienne
    "tems": "temps", "longtems": "longtemps", "sçavoir": "savoir",
    "foible": "faible", "foibles": "faible", "foiblesse": "faiblesse",
    "jetter": "jeter", "appeller": "appeler", "appellé": "appeler",
    "appelloit": "appeler", "appellent": "appeler", "hazard": "hasard",
    "loix": "loi", "roy": "roi", "voye": "voie", "hyver": "hiver",
    "croyent": "croire", "bled": "blé", "bles": "blé",
    "desir": "désir", "desirs": "désir",
    # --- gentilés en -ois
    "anglois": "anglais", "hollandois": "hollandais",
    "francois": "français", "françois": "français",
    # --- pluriels en -ans / -ens
    "enfans": "enfant", "habitans": "habitant", "sentimens": "sentiment",
    "mouvemens": "mouvement", "négocians": "négociant", "ornemens": "ornement",
    "jugemens": "jugement", "parens": "parent", "bâtimens": "bâtiment",
    # --- accents absents
    "etat": "état", "etats": "état", "eglise": "église", "eglises": "église",
    "ile": "île", "isle": "île", "ame": "âme", "ames": "âme",
    "premiere": "premier", "premieres": "premier", "derniere": "dernier",
    "dernieres": "dernier", "entiere": "entier", "entierement": "entièrement",
    "particuliere": "particulier", "particulieres": "particulier",
    "particulierement": "particulièrement", "troisieme": "troisième",
    "maniere": "manière", "manieres": "manière", "matiere": "matière",
    "matieres": "matière", "piece": "pièce", "pieces": "pièce",
    "regle": "règle", "regles": "règle", "espece": "espèce", "especes": "espèce",
    "espéce": "espèce", "lumiere": "lumière", "derriere": "derrière",
    "chere": "cher", "frere": "frère", "freres": "frère", "pere": "père",
    "peres": "père", "mere": "mère", "siecle": "siècle", "scene": "scène",
    "zele": "zèle", "colere": "colère", "remede": "remède",
    "decembre": "décembre", "priere": "prière", "prieres": "prière",
    "necessaire": "nécessaire", "interêt": "intérêt",
    "consequence": "conséquence", "considerable": "considérable",
    "evangile": "évangile", "evêque": "évêque", "evêques": "évêque",
    "ecriture": "écriture", "egypte": "égypte", "grece": "grèce",
    "maitre": "maître", "maitres": "maître", "poëte": "poète", "poëtes": "poète",
    "general": "général", "present": "présent", "verité": "vérité",
    "differens": "différent", "differentes": "différent",
    "etrangers": "étranger", "privilege": "privilège", "privileges": "privilège",
    # --- œ écrit oe
    "coeur": "cœur", "coeurs": "cœur", "moeurs": "mœurs", "oeil": "œil",
    "oeuvre": "œuvre", "oeuvres": "œuvre", "voeux": "vœu", "soeur": "sœur",
    # --- mots épinglés (homographes à ne pas fusionner)
    "paris": "paris", "cens": "cens", "vit": "vit", "pompée": "pompée",
    "denis": "denis", "paroisse": "paroisse", "fils": "fils",
    "parti": "parti", "part": "part", "partie": "partie",
    "cours": "cours", "sens": "sens", "lit": "lit",
    "cité": "cité", "marie": "marie", "biens": "biens", "fonds": "fonds",
    # --- déterminants juridiques : Pie les range sous « dédire »
    "desdits": "ledit", "desdites": "ledit",
}

# Bruit écarté de la liste des mots conceptuels (raison « bruit_manuel »).
# Seulement des cas sûrs : fragments de mots coupés (con, ment, ion...),
# abréviations (liv, tom, mme), latin, anglais, restes OCR, ſ lu comme f
# (fous=sous, fes=ses, fans=sans, foin=soin), variantes sans accent de
# mots-outils (tres, apres, meme, déja, voila).
MANUAL_NOISE = set("""
con ment ion ions ture sion eur rai eli vou
ent ine lon der ren dan pen mar pou che ges ger rent roit loit tent ront core
tie cest voi coumme clle lle ess ere cui gue ily ien ausi dant nes els fai
tot oit ais ain lei ili ita tic bis cre rei ante parte una tri lir tin ron lan
lans sen ide ire nir rem mme cor ers ois nant van ter tom fix liv res pre far
fic inter
pro per tibi
can are let die different use
fous fes fans fan foin foins
tres apres meme déja voila aye
""".split())
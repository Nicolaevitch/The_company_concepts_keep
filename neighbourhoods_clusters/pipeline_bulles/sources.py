"""
Les 5 modèles de la pipeline et leurs dossiers. Chaque modèle est traité à part, dans son propre
dossier : les résultats de Word2Vec et des BERT ne sont jamais mélangés.

Tous les modèles sont entraînés (ou fine-tunés) sur le même corpus harmonisé en tokens ET en
genres : jeu B, sous-corpus s<k> (s1 par défaut).

    voisins : Word2Vec  corpus/graphe_voisins/equilibre_B_s<k>/          (etape_0, via step_c1)
              BERT      corpus/graphe_voisins_bert/<modèle>/B_s<k>/      (pipeline_2/step2_bert_voisins.py)
    sorties : corpus/pipeline_bulles/<modèle>_B_s<k>_k<K>/1_bulles, 2_clusters
    pages   : corpus/pipeline_bulles/web/   (un seul site ; data/<modèle>_B_s<k>_k<K>/ par modèle)

Variante de périodes : --exclure 1789-1802 (étapes 1 à 3) refait bulles et clusters sans cette
décennie, dans un dossier à part (<modèle>_B_s1_k50_sans1789), à partir des mêmes voisins. Le
vocabulaire reste celui des 10 décennies : seule la fenêtre change, la comparaison est directe.

Relancer une étape efface ses anciennes sorties ET celles des étapes suivantes pour ce modèle
(effacer_aval) : on ne garde jamais des fichiers de deux versions différentes côte à côte.
"""
import json
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import chemins  # noqa: E402

JEU = "B"
MODELES = ["word2vec", "camembert-base", "dalembert", "flaubert-base-cased", "bert-europeana"]
LIBELLES = {"word2vec": "Word2Vec", "camembert-base": "CamemBERT", "dalembert": "D'AlemBERT",
            "flaubert-base-cased": "FlauBERT", "bert-europeana": "BERT Europeana"}
RACINE = chemins.NEW_CORPUS / "pipeline_bulles"
WEB = RACINE / "web"
PERIODES = list(chemins.PERIODS)     # décennies traitées (toutes, sauf --exclure)
SUFFIXE = ""                         # "_sans1789" quand des décennies sont exclues


def appliquer(args):
    """Après parse_args : fixe les décennies traitées et le suffixe des dossiers."""
    global PERIODES, SUFFIXE
    exclues = getattr(args, "exclure", None) or []
    PERIODES = [p for p in chemins.PERIODS if p not in exclues]
    SUFFIXE = ("_sans" + "-".join(p[:4] for p in chemins.PERIODS if p in exclues)) if exclues else ""
    if len(PERIODES) < 3:
        raise SystemExit("il faut garder au moins 3 décennies")
    if exclues:
        print(f"Décennies exclues : {', '.join(exclues)} → {len(PERIODES)} décennies "
              f"({PERIODES[0]} à {PERIODES[-1]}), dossiers *{SUFFIXE}")
    return PERIODES


def knn_dir(modele: str, sc: int = 1) -> Path:
    if modele == "word2vec":
        return chemins.GRAPHE_DIR / f"equilibre_{JEU}_s{sc}"
    return chemins.GRAPHE_BERT_DIR / modele / f"{JEU}_s{sc}"


def nom(modele: str, sc: int = 1, k: int = 50, suffixe: str = None) -> str:
    """Nom du dossier de sorties d'un modèle (et de ses données sur le site)."""
    return f"{modele}_{JEU}_s{sc}_k{k}" + (SUFFIXE if suffixe is None else suffixe)


def sortie(modele: str, sc: int = 1, k: int = 50, suffixe: str = None) -> Path:
    return RACINE / nom(modele, sc, k, suffixe)


def ajouter_arguments(ap, k=True):
    ap.add_argument("--modeles", nargs="+", default=MODELES, choices=MODELES,
                    help="modèles à traiter (défaut : les 5), chacun dans son dossier")
    ap.add_argument("--sous-corpus", type=int, default=1, help="sous-corpus du jeu B (défaut : 1)")
    if k:
        ap.add_argument("--k", type=int, default=50, help="taille des bulles")
        ap.add_argument("--exclure", nargs="+", default=[], choices=list(chemins.PERIODS), metavar="DÉCENNIE",
                        help="décennies laissées de côté (ex. 1789-1802) : résultats dans un dossier à part")


def effacer_aval(modele: str, sc: int, k: int, depuis: int, suffixe: str = None):
    """Efface les sorties de l'étape `depuis` et des suivantes pour un modèle (et un K), avant de
    les refaire : bulles (1), clusters (2), données du site (3). Les autres modèles ne sont pas touchés."""
    base = sortie(modele, sc, k, suffixe)
    dossiers = [(1, base / "1_bulles"), (2, base / "2_clusters"), (3, WEB / "data" / nom(modele, sc, k, suffixe))]
    effaces = []
    for etape, d in dossiers:
        d = chemins.verifier_ecriture(d)
        if etape >= depuis and d.exists():
            shutil.rmtree(d)
            effaces.append(str(d))
    if depuis <= 3:
        ecrire_sources()
    return effaces


def effacer_aval_tous_k(modele: str, sc: int, depuis: int = 1):
    """Idem pour toutes les tailles de bulles et variantes de périodes déjà calculées (après un
    nouveau calcul des voisins)."""
    effaces = []
    for d in sorted(RACINE.glob(f"{modele}_{JEU}_s{sc}_k*")):
        m = re.fullmatch(rf"{re.escape(modele)}_{JEU}_s{sc}_k(\d+)(_sans[\d-]+)?", d.name)
        if m:
            effaces += effacer_aval(modele, sc, int(m.group(1)), depuis, m.group(2) or "")
    return effaces


def ecrire_sources():
    """data/sources.json : les modèles dont les données du site existent (lu par les pages)."""
    data = WEB / "data"
    if not data.is_dir():
        return []
    dispo = []
    for d in sorted(data.iterdir()):
        if (d / "index.json").exists():
            modele = next((m for m in MODELES if d.name.startswith(m + "_")), d.name)
            m = re.fullmatch(rf"{re.escape(modele)}_{JEU}_s(\d+)_k(\d+)(?:_sans([\d-]+))?", d.name)
            extra = [] if not m else ([f"s{m.group(1)}"] if m.group(1) != "1" else []) \
                + ([f"k{m.group(2)}"] if m.group(2) != "50" else []) \
                + ([f"sans {', '.join(p for p in chemins.PERIODS if p[:4] in m.group(3).split('-'))}"] if m.group(3) else [])
            if not m:
                extra = [d.name[len(modele) + 1:]]
            dispo.append({"id": d.name, "modele": modele,
                          "libelle": LIBELLES.get(modele, modele) + (f" ({' · '.join(extra)})" if extra else "")})
    dispo.sort(key=lambda x: (MODELES.index(x["modele"]) if x["modele"] in MODELES else 99, x["id"]))
    with open(chemins.verifier_ecriture(data / "sources.json"), "w", encoding="utf-8") as f:
        json.dump(dispo, f, ensure_ascii=False)
    return dispo
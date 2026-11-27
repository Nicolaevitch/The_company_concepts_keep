"""
ÉTAPE 0 — LES VOISINS DES MOTS, POUR LES 5 MODÈLES
======================================================================
Tous les modèles sont entraînés (Word2Vec) ou fine-tunés (BERT) sur le même corpus harmonisé en
tokens ET en genres : jeu B, sous-corpus s<k> (s1 par défaut). Pour chacun, ce script prépare les
100 plus proches voisins de chaque mot étudié, décennie par décennie (100 : de quoi compléter les
bulles de 50 quand on retire les variantes graphiques du mot central).

  Word2Vec  modèles de pipeline_2/step_t1_sample_and_train.py (ancien projet, lecture seule) :
            Simplified_pipeline_ahead_of_their_time/corpus_pipeline2/modeles_equilibres/B/s<k>/
            → pipeline_principale/step_c1_mutual_knn_diagnostic.py → corpus/graphe_voisins/equilibre_B_s<k>/
  BERT      camembert-base, dalembert, flaubert-base-cased, bert-europeana, fine-tunés sur le même
            sous-corpus → pipeline_2/step2_bert_voisins.py → corpus/graphe_voisins_bert/<modèle>/B_s<k>/
            Les prototypes (moyenne des vecteurs contextuels d'un mot) demandent le GPU et sont longs :
            s'ils existent déjà, seuls les voisins sont recalculés à 100 (--voisins-seuls, rapide) ;
            sinon le script donne la commande à lancer sur le GPU.

Un modèle déjà prêt (voisins présents, 100 par mot, prototypes BERT faits avec les mêmes paramètres)
n'est pas recalculé, sauf avec --recalculer. Quand ses voisins sont recalculés, les anciennes sorties
de ce modèle (voisins, bulles, clusters, données du site) sont effacées : pas de mélange de versions.
Les prototypes BERT (longs à calculer) sont gardés s'ils ont les mêmes paramètres, refaits sinon
(ou avec --recalculer-prototypes).

Usage (depuis /data/corpora/mdejurquet/cluster_devolution, venv activé) :
    python3 pipeline_bulles/etape_0_voisins.py                      # les 5 modèles, sous-corpus 1
    python3 pipeline_bulles/etape_0_voisins.py --modeles word2vec dalembert
    python3 pipeline_bulles/etape_0_voisins.py --sous-corpus 2
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import chemins  # noqa: E402
import sources  # noqa: E402

K_VOISINS = 100
MODELES_W2V = chemins.OLD_ROOT / "corpus_pipeline2" / "modeles_equilibres"
STEP_C1 = chemins.NEW_ROOT / "pipeline_principale" / "step_c1_mutual_knn_diagnostic.py"


def trouver_step_bert(chemin=None):
    """step2_bert_voisins.py : chemin donné, sinon cherché dans les dossiers du projet."""
    if chemin:
        return Path(chemin)
    trouves = sorted(chemins.NEW_ROOT.glob("*/step2_bert_voisins.py")) + sorted(chemins.NEW_ROOT.glob("*/*/step2_bert_voisins.py"))
    return trouves[0] if trouves else None


def voisins_prets(d: Path) -> int:
    """Nombre de voisins par mot si les 10 fichiers existent, 0 sinon."""
    if not (d / "common_words.txt").exists() or any(not (d / f"knn_{p}.npz").exists() for p in chemins.PERIODS):
        return 0
    return int(np.load(d / f"knn_{chemins.PERIODS[0]}.npz")["idx"].shape[1])


def prototypes_ok(protos: Path, max_occ: int) -> bool:
    """Les 10 prototypes existent et ont été faits avec max_occ occurrences par mot
    (paramètre enregistré, ou reconnu dans `used` pour les fichiers plus anciens)."""
    for p in chemins.PERIODS:
        f = protos / f"{p}.npz"
        if not f.exists():
            return False
        try:
            z = np.load(f, allow_pickle=False)
            eu = json.loads(str(z["parametres"]))["max_occ"] if "parametres" in z.files else int(z["used"].max())
        except Exception:
            return False
        if eu != max_occ:
            return False
    return True


def mots(d: Path) -> int:
    return sum(1 for l in open(d / "common_words.txt", encoding="utf-8") if l.strip())


def main():
    ap = argparse.ArgumentParser()
    sources.ajouter_arguments(ap, k=False)
    ap.add_argument("--recalculer", action="store_true", help="recalculer même si les voisins sont prêts")
    ap.add_argument("--recalculer-prototypes", action="store_true",
                    help="BERT : refaire aussi les prototypes (long, GPU) même s'ils ont les mêmes paramètres")
    ap.add_argument("--gpu", default=None, help="BERT : numéro de GPU, si les prototypes doivent être calculés")
    ap.add_argument("--max-occ", type=int, default=300,
                    help="BERT : occurrences au plus par mot pour un prototype (300, comme les prototypes déjà calculés)")
    ap.add_argument("--batch-size", type=int, default=256, help="BERT : phrases par lot sur le GPU")
    ap.add_argument("--step-bert", default=None, help="chemin de step2_bert_voisins.py (sinon cherché dans le projet)")
    args = ap.parse_args()
    step_bert = trouver_step_bert(args.step_bert)
    sc, jeu = args.sous_corpus, sources.JEU
    bilan = []
    for modele in args.modeles:
        lib = sources.LIBELLES[modele]
        out = chemins.verifier_ecriture(sources.knn_dir(modele, sc))
        n = voisins_prets(out)
        protos = out / "prototypes"
        complets = modele != "word2vec" and prototypes_ok(protos, args.max_occ) and not args.recalculer_prototypes
        if n >= K_VOISINS and not args.recalculer and (modele == "word2vec" or complets):
            bilan.append(f"✓ {lib:<15} prêt : {mots(out):,} mots, {n} voisins ({out})")
            continue
        print(f"\n=== {lib} ({jeu}/s{sc}) → {out}")
        if modele == "word2vec":
            models = MODELES_W2V / jeu / f"s{sc}"
            manquants = [p for p in chemins.PERIODS if not (models / f"model_free_{p}.bin").exists()]
            if manquants:
                bilan.append(f"✗ {lib:<15} modèles absents dans {models} pour {', '.join(manquants)}")
                continue
            cmd = [sys.executable, str(STEP_C1), "--models-dir", str(models), "--k", str(K_VOISINS), "--out-dir", str(out)]
        else:
            if step_bert is None or not step_bert.exists():
                etat = f"voisins existants : {n} par mot" if n else "aucun voisin"
                bilan.append(f"✗ {lib:<15} step2_bert_voisins.py introuvable dans {chemins.NEW_ROOT} ({etat}) : "
                             f"donner son chemin avec --step-bert")
                continue
            print(f"  script : {step_bert}")
            cmd = [sys.executable, str(step_bert), "--jeux", jeu, "--sous-corpus", str(sc), "--models", modele,
                   "--k", str(K_VOISINS), "--max-occ", str(args.max_occ), "--batch-size", str(args.batch_size), "--tag", modele] \
                + (["--voisins-seuls"] if complets else []) + (["--gpu", args.gpu] if args.gpu else []) \
                + (["--recalculer"] if args.recalculer_prototypes else [])
            if not complets and not args.gpu:
                bilan.append(f"✗ {lib:<15} prototypes absents ou faits avec d’autres paramètres : calcul long sur GPU, à lancer à part :\n"
                             f"      python3 {step_bert} --jeux {jeu} --sous-corpus {sc} "
                             f"--models {modele} --k {K_VOISINS} --max-occ {args.max_occ} --gpu 0\n"
                             f"    (ou relancer ce script avec --gpu 0)")
                continue
        # nouvelle version des voisins : tout ce qui venait de l'ancienne est effacé pour ce modèle
        for d in sources.effacer_aval_tous_k(modele, sc, depuis=1):
            print(f"  ancienne version effacée : {d}")
        if modele == "word2vec" and out.exists():
            shutil.rmtree(out)
            print(f"  ancienne version effacée : {out}")
        r = subprocess.run(cmd)
        n = voisins_prets(out)
        if r.returncode != 0 or n == 0:
            bilan.append(f"✗ {lib:<15} échec du calcul des voisins (voir le journal ci-dessus)")
        else:
            bilan.append(f"✓ {lib:<15} calculé : {mots(out):,} mots, {n} voisins ({out})")
    print("\n" + "─" * 70 + f"\nVOISINS, jeu {jeu} sous-corpus {sc}\n" + "\n".join(bilan))
    print("\nSuite (les modèles prêts sont traités, les autres signalés) :\n"
          "  python3 pipeline_bulles/etape_1_bulles.py" + ("" if sc == 1 else f" --sous-corpus {sc}") + "\n"
          "  python3 pipeline_bulles/etape_2_clusters.py" + ("" if sc == 1 else f" --sous-corpus {sc}") + "\n"
          "  python3 pipeline_bulles/etape_3_web.py" + ("" if sc == 1 else f" --sous-corpus {sc}"))


if __name__ == "__main__":
    main()
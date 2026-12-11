"""Analyse finale des ep-* : familles, puis modèles dans chaque famille, avec un seuil en unités de bruit.

Différences avec run.py (ce qu'on a appris sur les vraies données) :
  - toutes les questions numérotées sont traitées ENSEMBLE (pas de découpage par catégorie : avec des modèles forts,
    certaines catégories ont un bruit nul et faussaient l'échelle) ;
  - le bruit est estimé sur les ep-* eux-mêmes, dans chaque famille (moitiés d'un même endpoint) ; le seuil z est donc
    exprimé en écarts-types de bruit, sans transfert depuis les ref-* (dont le modèle est bien plus faible) ;
  - on peut combiner plusieurs fichiers de réponses (anciennes + nouvelles collectes).

    python src/final_ep.py --answers data/answers.jsonl --n-families 3 --z 3 --out resultats/soumission_v3.csv
"""
import argparse
import sys

import numpy as np

from cluster import cluster, letters, write_csv
from data import build_answers, load_answers
from stats import Gram, noise_floor

np.set_printoptions(precision=1, suppress=True, linewidth=200)


def zmatrix(sub, kernel, B, seed):
    g = Gram(sub, kernel)
    D = g.mmd2(sub.ep, len(sub.endpoints))
    v = noise_floor(sub, g, B, seed)
    mu = float(np.nanmedian(np.nanmean(v, 0)) * 0.5)
    sd = float(np.nanmedian(np.nanstd(v, 0)) * 0.5)
    if not np.isfinite(sd) or sd <= 1e-9:
        sys.exit("Bruit nul ou incalculable : il faut au moins 4 réponses par (endpoint, prompt).")
    Z = (D - mu) / sd
    np.fill_diagonal(Z, 0.0)
    return Z, sd


def show(names, M):
    print("      " + " ".join(f"{n[-2:]:>5}" for n in names))
    for n, r in zip(names, M):
        print(f"  {n[-2:]:>3} " + " ".join(f"{x:5.1f}" for x in r))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--answers", nargs="+", default=["data/answers.jsonl"])
    ap.add_argument("--kernel", default="items_core")
    ap.add_argument("--family-kernel", default="items_strict")
    ap.add_argument("--n-families", type=int, default=3)
    ap.add_argument("--z", type=float, default=3.0, help="seuil : au-dessus de z écarts-types de bruit = modèles différents")
    ap.add_argument("--method", default="average")
    ap.add_argument("--B", type=int, default=60, help="tirages pour le plancher de bruit")
    ap.add_argument("--out", default="resultats/soumission_v3.csv")
    a = ap.parse_args()

    rows = [r for f in a.answers for r in load_answers(f, "ep-")]
    ans = build_answers(rows, "char")
    c = ans.counts()
    print(f"{len(ans)} réponses, {len(ans.endpoints)} endpoints, {len(ans.prompt_ids)} prompts, "
          f"réponses par (endpoint, prompt) : médiane {np.median(c[c > 0]):.0f}")

    # 1) familles
    Dall = Gram(ans, a.family_kernel).mmd2(ans.ep, len(ans.endpoints))
    fam = cluster(Dall, None, a.n_families, a.method)
    out = []
    for f in range(fam.max() + 1):
        members = [ans.endpoints[i] for i in np.where(fam == f)[0]]
        F = letters(f)
        print(f"\nFamille {F} ({len(members)} endpoints) : {', '.join(m[-2:] for m in members)}")
        if len(members) == 1:
            out.append((members[0], F, F + "1"))
            continue
        # 2) modèles dans la famille
        sub = ans.only_endpoints(members)
        Z, sd = zmatrix(sub, a.kernel, a.B, f)
        print(f"  distances en écarts-types de bruit (bruit = {sd:.4f})")
        show(members, Z)
        lab = cluster(Z, a.z, None, a.method)
        groups = {}
        for m, l in zip(members, lab):
            groups.setdefault(l, []).append(m)
            out.append((m, F, f"{F}{l + 1}"))
        print("  modèles : " + "  ".join("{" + ",".join(x[-2:] for x in g) + "}" for g in groups.values()))

    out.sort()
    write_csv(out, a.out)
    print(f"\n{a.out} écrit ({len(out)} endpoints)")


if __name__ == "__main__":
    main()

"""Tests exacts « question par question » entre endpoints (version 2 de la méthode).

DONNÉES. Pour chaque endpoint e et chaque question numérotée i (un item d'un prompt de faits, calcul ou QCM), on a
R réponses (en général 4), normalisées (core_answer : forme canonique, mise en forme ignorée). On note n_e,i(v) le
nombre de fois où e a répondu v à la question i.

TROIS STATISTIQUES pour une paire (a, b), toutes des sommes sur les questions i :
  - "modal"  : T = somme_i  min(f_a,i, f_b,i) * 1{ m_a,i != m_b,i }
               m = réponse majoritaire, f = sa fréquence. Compte les questions où les deux endpoints ont des
               réponses majoritaires DIFFÉRENTES, pondérées par leur assurance. Intuition : une température plus
               haute ou plus basse aplatit ou resserre les probabilités sans changer leur ORDRE (softmax(l/T) garde
               le classement), donc la réponse majoritaire attendue est la même ; un LoRA ou une quantification
               peuvent la changer. C'est la statistique la plus robuste au déguisement « température ».
  - "chi2"   : T = somme_i  chi2 d'homogénéité entre les comptes de a et de b (test classique d'égalité de deux
               lois catégorielles). Le plus puissant pour détecter TOUTE différence de loi, y compris de dispersion
               (donc aussi la température : à utiliser comme second avis).
  - "mmd"    : T = somme_i  MMD2 non biaisé avec le noyau « égal / pas égal » (ce que faisait items_core).

CALIBRATION EXACTE PAR PERMUTATION (remplace le plancher de bruit et son facteur 0,5 approximatif). Sous H0
« a et b ont la même loi », les réponses de a et b à une question sont échangeables. On mélange donc, question par
question, les R_a + R_b réponses, on les redistribue en deux groupes de tailles R_a et R_b, et on recalcule T ;
on répète B fois. On en tire :
  - p = (1 + #{T_perm >= T_obs}) / (B + 1)    : p-valeur exacte (validité garantie, sans approximation) ;
  - z = (T_obs - moyenne(T_perm)) / écart-type(T_perm) : taille de l'écart en unités de bruit, avec la moyenne et
    l'écart-type EXACTS du bruit pour cette paire (et non une approximation commune).
Ce test de permutation stratifié est la méthode standard (Good, « Permutation Tests ») ; c'est aussi ce que fait
permutation_test() de mmd.py, mais ici question par question.

DÉCISION. Dans chaque famille, classification hiérarchique (liaison moyenne) sur la matrice des z, coupée au seuil
--z (3 par défaut, soit un écart d'environ 3 écarts-types de bruit, p ~ 0,001). On affiche aussi les paires
significatives après correction de Benjamini-Hochberg (contrôle du taux de fausses découvertes) sur les p-valeurs.

    python src/itemtests.py ref --answers data/pool_answers.jsonl --truth data/practice_answers.csv --stat chi2
    python src/itemtests.py ep  --answers data/answers.jsonl --stat chi2 --z 3 --out submission_v3.csv
"""
from __future__ import annotations

import argparse
import collections
import itertools
import json
import sys

import numpy as np

from cluster import cluster, letters, read_truth, score, write_csv
from stats import core_answer, parse_items

np.set_printoptions(precision=1, suppress=True, linewidth=200)
ABSENT = "<absent>"


# ----------------------------------------------------------------- table des réponses par question
def load_items(paths, prefix):
    """-> (endpoints, items, codes) ; codes[e][i] = liste des réponses (entiers) de l'endpoint e à la question i."""
    rows = []
    for p in paths:
        with open(p, encoding="utf-8") as f:
            rows += [json.loads(l) for l in f if l.strip()]
    rows = [r for r in rows if r["endpoint"].startswith(prefix)]
    by = collections.defaultdict(list)                       # (endpoint, prompt) -> [dict q -> réponse]
    for r in rows:
        by[(r["endpoint"], str(r["id"]))].append(parse_items(r.get("response") or ""))
    eps = sorted({e for e, _ in by})
    # questions d'un prompt : numéros vus dans au moins 30 % des réponses à ce prompt (évite les numéros parasites)
    qcount = collections.defaultdict(collections.Counter)
    ncount = collections.Counter()
    for (e, p), lst in by.items():
        for d in lst:
            ncount[p] += 1
            qcount[p].update(d.keys())
    items = [(p, q) for p in sorted(qcount) for q in sorted(qcount[p]) if qcount[p][q] >= 0.3 * ncount[p]]
    vocab = {it: {} for it in items}
    codes = {e: {} for e in eps}
    for (e, p), lst in by.items():
        for q in (q for (pp, q) in items if pp == p):
            vals = [core_answer(d[q]) if q in d else ABSENT for d in lst]
            codes[e][(p, q)] = [vocab[(p, q)].setdefault(v, len(vocab[(p, q)])) for v in vals]
    return eps, items, codes


# ----------------------------------------------------------------- statistiques (vectorisées)
def _stat(X, ra, kind):
    """X : (..., I, n) codes, les ra premières colonnes = endpoint a. Renvoie T : (...)."""
    if kind == "modal":
        def mode(Y):
            cnt = (Y[..., :, None] == Y[..., None, :]).sum(-1)
            j = cnt.argmax(-1)
            return np.take_along_axis(Y, j[..., None], -1)[..., 0], cnt.max(-1) / Y.shape[-1]
        ma, fa = mode(X[..., :ra])
        mb, fb = mode(X[..., ra:])
        return (np.minimum(fa, fb) * (ma != mb)).sum(-1)
    n = X.shape[-1]
    rb = n - ra
    eq = X[..., :, None] == X[..., None, :]                   # (..., I, n, n)
    if kind == "mmd":
        sa = eq[..., :ra, :ra].sum((-1, -2)) - ra
        sb = eq[..., ra:, ra:].sum((-1, -2)) - rb
        sab = eq[..., :ra, ra:].sum((-1, -2))
        return (sa / (ra * (ra - 1)) + sb / (rb * (rb - 1)) - 2 * sab / (ra * rb)).sum(-1)
    if kind == "chi2":
        ca = eq[..., :, :ra].sum(-1).astype(float)            # pour chaque position : nb de réponses égales chez a
        cb = eq[..., :, ra:].sum(-1).astype(float)
        tot = ca + cb
        p = tot / n
        term = ((ca - ra * p) ** 2 / (ra * p) + (cb - rb * p) ** 2 / (rb * p)) / tot
        return term.sum((-1, -2))
    raise ValueError(kind)


def pair_test(ca, cb, kind, B, rng):
    """ca, cb : listes (une par question) des codes de a et b. Renvoie (T_obs, z, p). Questions groupées par tailles."""
    groups = collections.defaultdict(list)
    for x, y in zip(ca, cb):
        if len(x) >= 1 and len(y) >= 1 and (kind != "mmd" or (len(x) >= 2 and len(y) >= 2)):
            groups[(len(x), len(y))].append(x + y)
    if not groups:
        return np.nan, np.nan, np.nan
    T_obs, T_perm = 0.0, np.zeros(B)
    for (ra, rb), lst in groups.items():
        X = np.array(lst)                                      # (I, n)
        T_obs += float(_stat(X, ra, kind))
        perm = np.argsort(rng.random((B,) + X.shape), axis=-1)
        Xp = np.take_along_axis(np.broadcast_to(X, (B,) + X.shape), perm, -1)
        T_perm += _stat(Xp, ra, kind)
    sd = T_perm.std()
    z = (T_obs - T_perm.mean()) / sd if sd > 1e-12 else (0.0 if T_obs <= T_perm.mean() else np.inf)
    p = (1 + (T_perm >= T_obs - 1e-12).sum()) / (B + 1)
    return T_obs, z, p


def pair_matrices(eps, items, codes, kind, B, seed):
    E = len(eps)
    Z, P = np.zeros((E, E)), np.ones((E, E))
    rng = np.random.default_rng(seed)
    for a, b in itertools.combinations(range(E), 2):
        ca = [codes[eps[a]].get(it, []) for it in items]
        cb = [codes[eps[b]].get(it, []) for it in items]
        _, z, p = pair_test(ca, cb, kind, B, rng)
        Z[a, b] = Z[b, a] = z
        P[a, b] = P[b, a] = p
    return Z, P


def bh_significant(P, q=0.05):
    """Paires significatives au seuil FDR q (Benjamini-Hochberg) parmi les paires i < j."""
    iu = np.triu_indices(len(P), 1)
    p = P[iu]
    order = np.argsort(p)
    m = len(p)
    ok = p[order] <= q * (np.arange(1, m + 1) / m)
    k = np.max(np.where(ok)[0]) + 1 if ok.any() else 0
    sig = np.zeros(m, dtype=bool)
    sig[order[:k]] = True
    S = np.zeros_like(P, dtype=bool)
    S[iu] = sig
    return S | S.T


def show(names, M, fmt="{:5.1f}"):
    print("      " + " ".join(f"{n[-2:]:>5}" for n in names))
    for n, r in zip(names, M):
        print(f"  {n[-2:]:>3} " + " ".join(fmt.format(x) if np.isfinite(x) else "  inf" for x in r))


METHOD = "average"


def partition(Zf, zthr):
    Zc = np.where(np.isfinite(Zf), Zf, 1e3)
    return cluster(Zc, zthr, None, METHOD)


# ----------------------------------------------------------------- familles (comme final_ep.py)
def families(paths, prefix, n_families):
    from data import build_answers, load_answers
    from stats import Gram
    rows = [r for f in paths for r in load_answers(f, prefix)]
    ans = build_answers(rows, "char")
    D = Gram(ans, "items_strict").mmd2(ans.ep, len(ans.endpoints))
    lab = cluster(D, None, n_families, "average")
    return {e: int(l) for e, l in zip(ans.endpoints, lab)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["ref", "ep"])
    ap.add_argument("--answers", nargs="+", required=True)
    ap.add_argument("--truth", default="data/practice_answers.csv")
    ap.add_argument("--stat", default="chi2", choices=["modal", "chi2", "mmd"])
    ap.add_argument("--z", type=float, default=3.0)
    ap.add_argument("--B", type=int, default=1000, help="permutations par paire")
    ap.add_argument("--n-families", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--method", default="average", choices=["average", "complete"],
                    help="liaison : average (moyenne des z entre groupes) ou complete (toutes les paires sous le seuil)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    global METHOD
    METHOD = a.method

    prefix = "ref-" if a.mode == "ref" else "ep-"
    eps, items, codes = load_items(a.answers, prefix)
    print(f"{len(eps)} endpoints, {len(items)} questions, statistique {a.stat}, {a.B} permutations par paire")

    if a.mode == "ref":
        truth = read_truth(a.truth)
        Z, P = pair_matrices(eps, items, codes, a.stat, a.B, a.seed)
        print("\nz (écart en unités de bruit exact, par permutation) :")
        show(eps, Z)
        for e in eps:
            print(f"  {e}: {truth.get(e, ('', '', ''))[2]}")
        S = bh_significant(P)
        print(f"\npaires significatives (Benjamini-Hochberg, 5 %) : {S.sum() // 2} sur {len(eps) * (len(eps) - 1) // 2}")
        print("\nMCC modèle selon le seuil z (le seuil n'est PAS réglé ici : regarder la valeur à z=3) :")
        for t in (1, 2, 3, 4, 5, 7, 10):
            lab = partition(Z, t)
            rows = [(e, "P", f"P{l}") for e, l in zip(eps, lab)]
            groups = collections.defaultdict(list)
            for e, l in zip(eps, lab):
                groups[l].append(e[-2:])
            print(f"  z={t:>2} : MCC {score(truth, rows)['model']:.3f}   " + " ".join("{" + ",".join(g) + "}" for g in groups.values()))
        return

    fam = families(a.answers, prefix, a.n_families)
    out = []
    for f in sorted(set(fam.values())):
        members = [e for e in eps if fam.get(e) == f]
        F = letters(f)
        print(f"\nFamille {F} ({len(members)} endpoints)")
        if len(members) == 1:
            out.append((members[0], F, F + "1"))
            continue
        Z, P = pair_matrices(members, items, codes, a.stat, a.B, a.seed + f)
        show(members, Z)
        S = bh_significant(P)
        print(f"  paires significatives (BH 5 %) : {S.sum() // 2} sur {len(members) * (len(members) - 1) // 2}")
        lab = partition(Z, a.z)
        groups = collections.defaultdict(list)
        for m, l in zip(members, lab):
            groups[l].append(m[-2:])
            out.append((m, F, f"{F}{l + 1}"))
        print("  modèles (z > %.1f = différents) : " % a.z + "  ".join("{" + ",".join(g) + "}" for g in groups.values()))
    if a.out:
        out.sort()
        write_csv(out, a.out)
        print(f"\n{a.out} écrit ({len(out)} endpoints)")


if __name__ == "__main__":
    main()

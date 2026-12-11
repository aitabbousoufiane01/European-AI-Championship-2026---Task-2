"""Méthode 3 : EMPREINTE D'ERREURS. Deux endpoints aux mêmes poids font les mêmes erreurs rares.

INTUITION. Un accord sur la bonne réponse ne prouve rien : presque tous les endpoints la donnent. Un accord sur une
réponse rare (par exemple la même erreur de calcul, « 72 x 76 = 5232 ») est presque une signature des poids. Un
déguisement de décodage (température, filigrane) ajoute des erreurs AU HASARD, qui ne se retrouvent pas chez les
autres endpoints ; un prompt système ou un persona change la forme, que l'extraction des réponses numérotées efface.
Les erreurs SYSTÉMATIQUES, elles, viennent des poids : c'est ce que cette méthode mesure.

1) SIMILARITÉ BRUTE entre a et b (dans une famille), somme sur les questions i et les réponses v :
       S_ab = somme_i somme_v  p_a,i(v) * p_b,i(v) * w_ab,i(v)
   p_a,i(v) : part des réponses de a à la question i égales à v ;
   w_ab,i(v) = -log q_ab,i(v) : rareté de v chez les AUTRES endpoints de la famille (a et b exclus, sinon un
   endpoint gonflerait lui-même la fréquence de ses propres erreurs), avec un lissage de 0,5 ;
   les réponses majoritaires dans la famille (fréquence > 50 %) sont ignorées : elles ne distinguent personne.

2) CORRECTION DU TAUX D'ERREUR. Un endpoint qui se trompe souvent partage plus d'erreurs avec tout le monde. On
   travaille sur L = log S et on retire les effets propres à chaque endpoint (double centrage, comme un modèle
   log-linéaire « ligne + colonne ») :
       D_ab = L_ab - L_a. - L_.b + L_..
   D_ab > 0 : a et b partagent PLUS d'erreurs rares que ne l'expliquent leurs taux d'erreur respectifs.

3) INCERTITUDE PAR BOOTSTRAP. On rééchantillonne, pour chaque endpoint et chaque prompt, ses réponses ENTIÈRES avec
   remise (les questions d'une même réponse restent ensemble, car leurs erreurs sont corrélées), on recalcule D,
   et z_ab = D_ab / écart-type_bootstrap(D_ab). z grand = excès de partage net par rapport au bruit d'échantillonnage.

4) GROUPES. Classification hiérarchique (liaison moyenne) sur la distance -z : deux groupes fusionnent si leur
   z moyen dépasse --z (1,5 par défaut). Comme ailleurs, la partition est transitive (exigence du CSV).

    python src/fingerprint.py ep  --answers data/answers.jsonl --z 1.5 --out submission_fp.csv
    python src/fingerprint.py ref --answers data/pool_answers.jsonl --truth data/practice_answers.csv
"""
from __future__ import annotations

import argparse
import collections

import numpy as np

from cluster import cluster, letters, read_truth, score, write_csv
from itemtests import families, load_items

np.set_printoptions(precision=2, suppress=True, linewidth=200)


# ----------------------------------------------------------------- données d'une famille
def family_tensors(members, items, codes):
    """Par prompt : X (E, Rmax, Q) codes (-1 = absent ou pas de réponse), nresp (E,), nombre de valeurs V."""
    by_prompt = collections.defaultdict(list)
    for (p, q) in items:
        by_prompt[p].append((p, q))
    out = []
    for p, its in by_prompt.items():
        R = [max((len(codes[e].get(it, [])) for it in its), default=0) for e in members]
        Rmax = max(R)
        if Rmax == 0:
            continue
        X = np.full((len(members), Rmax, len(its)), -1, dtype=np.int64)
        for k, e in enumerate(members):
            for j, it in enumerate(its):
                c = codes[e].get(it, [])
                X[k, :len(c), j] = c
        V = int(X.max()) + 1
        out.append((X, np.array(R), max(V, 1)))
    return out


def similarity(tensors, idx=None):
    """S (E, E). idx : pour chaque prompt, indices (E, Rmax) des réponses à utiliser (bootstrap), ou None."""
    S = None
    for t, (X, R, V) in enumerate(tensors):
        E, Rmax, Q = X.shape
        Xb = X if idx is None else np.take_along_axis(X, idx[t][:, :, None], 1)
        valid = Xb >= 0
        onehot = np.zeros((E, Q, V))
        e_ix, r_ix, q_ix = np.nonzero(valid)
        np.add.at(onehot, (e_ix, q_ix, Xb[e_ix, r_ix, q_ix]), 1.0)          # comptes c_e,i(v)
        n = onehot.sum(-1)                                                   # (E, Q) réponses présentes
        with np.errstate(divide="ignore", invalid="ignore"):
            P = np.where(n[..., None] > 0, onehot / n[..., None], 0.0)       # p_e,i(v)
        C, N = onehot.sum(0), n.sum(0)                                       # comptes de la famille
        major = C / np.maximum(N, 1)[:, None] > 0.5                          # réponses majoritaires : ignorées
        # rareté chez les autres : (C - c_a - c_b + 0,5) / (N - n_a - n_b + 0,5 V), pour toutes les paires
        Co = C[None, None] - onehot[:, None] - onehot[None, :]               # (E, E, Q, V)
        No = N[None, None] - n[:, None] - n[None, :]                         # (E, E, Q)
        q = (np.maximum(Co, 0) + 0.5) / (np.maximum(No, 0)[..., None] + 0.5 * V)
        w = np.where(major[None, None], 0.0, -np.log(q))
        s = np.einsum("aqv,bqv,abqv->ab", P, P, w)
        S = s if S is None else S + s
    np.fill_diagonal(S, np.nan)
    return S


def residual(S):
    """D = log S corrigé des effets ligne et colonne (double centrage, hors diagonale)."""
    L = np.log(np.maximum(S, 1e-9))
    E = len(L)
    off = ~np.eye(E, dtype=bool)
    r = np.array([L[i, off[i]].mean() for i in range(E)])
    m = L[off].mean()
    D = L - r[:, None] - r[None, :] + m
    np.fill_diagonal(D, 0.0)
    return D


def fingerprint_z(tensors, B, rng):
    S = similarity(tensors)
    D = residual(S)
    boots = []
    for _ in range(B):
        idx = []
        for X, R, V in tensors:
            E, Rmax, _ = X.shape
            ix = np.zeros((E, Rmax), dtype=np.int64)
            for e in range(E):
                if R[e] > 0:
                    ix[e, :R[e]] = rng.integers(0, R[e], R[e])
                    ix[e, R[e]:] = Rmax - 1 if R[e] == Rmax else R[e]       # positions de remplissage (codes -1)
            idx.append(ix)
        boots.append(residual(similarity(tensors, idx)))
    sd = np.std(np.array(boots), axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        Z = np.where(sd > 1e-9, D / sd, 0.0)
    np.fill_diagonal(Z, 0.0)
    return S, D, Z


def groups_from_z(Z, zthr):
    return cluster(-Z, -zthr, None, "average")


def show(names, M, fmt="{:5.1f}"):
    print("      " + " ".join(f"{n[-2:]:>5}" for n in names))
    for n, r in zip(names, M):
        print(f"  {n[-2:]:>3} " + " ".join("    ." if not np.isfinite(x) else fmt.format(x) for x in r))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["ref", "ep"])
    ap.add_argument("--answers", nargs="+", required=True)
    ap.add_argument("--truth", default="data/practice_answers.csv")
    ap.add_argument("--z", type=float, default=1.5, help="z moyen minimal d'excès de partage pour regrouper")
    ap.add_argument("--B", type=int, default=200, help="tirages bootstrap")
    ap.add_argument("--n-families", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    prefix = "ref-" if a.mode == "ref" else "ep-"
    eps, items, codes = load_items(a.answers, prefix)
    print(f"{len(eps)} endpoints, {len(items)} questions, {a.B} tirages bootstrap")

    if a.mode == "ref":
        truth = read_truth(a.truth)
        S, D, Z = fingerprint_z(family_tensors(eps, items, codes), a.B, rng)
        print("\nz d'excès de partage d'erreurs rares :")
        show(eps, Z)
        for e in eps:
            print(f"  {e}: {truth.get(e, ('', '', ''))[2]}")
        for t in (0.5, 1, 1.5, 2, 3):
            lab = groups_from_z(Z, t)
            rows = [(e, "P", f"P{l}") for e, l in zip(eps, lab)]
            g = collections.defaultdict(list)
            for e, l in zip(eps, lab):
                g[l].append(e[-2:])
            print(f"  z={t:>3} : MCC {score(truth, rows)['model']:.3f}   " + " ".join("{" + ",".join(v) + "}" for v in g.values()))
        return

    fam = families(a.answers, prefix, a.n_families)
    out = []
    for f in sorted(set(fam.values())):
        members = [e for e in eps if fam.get(e) == f]
        F = letters(f)
        print(f"\nFamille {F} ({len(members)} endpoints)")
        if len(members) <= 2:
            for k, m in enumerate(members):
                out.append((m, F, f"{F}{k + 1}"))
            continue
        S, D, Z = fingerprint_z(family_tensors(members, items, codes), a.B, rng)
        print("  z d'excès de partage d'erreurs rares (grand = mêmes erreurs = mêmes poids probables) :")
        show(members, Z)
        for k, m in enumerate(members):
            o = [j for j in np.argsort(-Z[k]) if j != k][:3]
            print(f"    {m[-2:]} -> " + ", ".join(f"{members[j][-2:]} ({Z[k, j]:.1f})" for j in o))
        lab = groups_from_z(Z, a.z)
        g = collections.defaultdict(list)
        for m, l in zip(members, lab):
            g[l].append(m[-2:])
            out.append((m, F, f"{F}{l + 1}"))
        print(f"  groupes (z moyen >= {a.z}) : " + "  ".join("{" + ",".join(v) + "}" for v in g.values()))
    if a.out:
        out.sort()
        write_csv(out, a.out)
        print(f"\n{a.out} écrit ({len(out)} endpoints)")


if __name__ == "__main__":
    main()

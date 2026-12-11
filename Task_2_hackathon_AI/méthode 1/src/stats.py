"""MMD entre endpoints (Gao et al., ICLR 2025), calculé pour tous les couples d'un coup.

Idée de calcul. Le noyau vaut 0 entre deux réponses à des prompts différents :
    k(z, z') = 1{x = x'} * k_y(y, y')
La grande matrice de Gram est donc diagonale par blocs (un bloc par prompt). On
calcule chaque bloc UNE fois (classe Gram), puis, pour n'importe quel découpage des
réponses en groupes (un groupe = un endpoint, ou une moitié d'endpoint pour le
bruit), on calcule DANS CHAQUE PROMPT le MMD2 non biaisé de toutes les paires
de groupes, et on moyenne sur les prompts (Gram.mmd2) :
    MMD2_p[a,b] = (S_p[a,a] - d_p[a])/(n_p[a](n_p[a]-1)) + (idem b) - 2 S_p[a,b]/(n_p[a] n_p[b])
    MMD2[a,b]   = moyenne sur les prompts p de MMD2_p[a,b]
Cet estimateur est non biaisé quand chaque endpoint reçoit R réponses à chaque
prompt. L'estimateur « poolé » de mmd2_from_gram (tous prompts mélangés, gardé
dans Gram.sums / mmd_from_sums) est biaisé vers le bas dans ce cas.

Noyaux (k_y) :
    "hamming" : fraction des positions identiques (article, éq. 7). Sensible aux
                décalages : un préambule ajouté décale tout le reste.
    "ngram"   : cosinus entre comptes de n-grammes de tokens (hachés). Insensible à la
                position, donc moins gêné par un préambule. Non testé dans l'article.
    "onehot"  : réponses identiques ou non (éq. 6).

Plancher de bruit : MMD entre deux moitiés aléatoires d'un MÊME endpoint (même
prompt de chaque côté). Il dit quelle valeur on obtient sans aucune différence de
modèle, et sert à exprimer les distances en écarts-types de bruit (z), comparables
d'une catégorie à l'autre.
"""
from __future__ import annotations

import re

import numpy as np

from data import PAD, Answers

KERNELS = ("hamming", "hamming_u", "ngram", "onehot", "items", "items_strict", "items_core")


# ----------------------------------------------------------------- noyaux sur un bloc
def _hamming(Y: np.ndarray, chunk: int = 64) -> np.ndarray:
    n, L = Y.shape
    K = np.empty((n, n))
    for s in range(0, n, chunk):
        K[s:s + chunk] = (Y[s:s + chunk, None, :] == Y[None, :, :]).mean(-1)
    return K


def _hamming_union(Y: np.ndarray, chunk: int = 64) -> np.ndarray:
    """Comme _hamming, mais la fraction est prise sur les positions où AU MOINS UNE des deux réponses a un
    token (le remplissage commun ne compte pas) : deux réponses courtes ne paraissent plus proches
    simplement parce qu'elles finissent tôt. Deux réponses vides valent 1."""
    n, L = Y.shape
    real = Y != PAD
    K = np.empty((n, n))
    for s in range(0, n, chunk):
        eq = (Y[s:s + chunk, None, :] == Y[None, :, :]) & real[s:s + chunk, None, :]
        union = real[s:s + chunk, None, :] | real[None, :, :]
        den = union.sum(-1)
        K[s:s + chunk] = np.where(den > 0, eq.sum(-1) / np.maximum(den, 1), 1.0)
    return K


def _ngram(Y: np.ndarray, n: int = 3, dim: int = 1 << 14) -> np.ndarray:
    X = np.zeros((len(Y), dim))
    for i, y in enumerate(Y):
        y = y[y != PAD]
        if len(y) < n:
            grams = [tuple(y)] if len(y) else [(-2,)]       # entier fixe (hash de str varie d'un run à l'autre)
        else:
            grams = [tuple(y[j:j + n]) for j in range(len(y) - n + 1)]
        for g in grams:
            X[i, hash(g) % dim] += 1.0
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    return X @ X.T


# ----------------------------------------------------------------- noyau « question par question »
_ITEM_LINE = re.compile(r"^\s*[*#>\-\s]*\(?(\d{1,2})\s*[.:)\]]\s*(.*?)\s*$")
_NUMERIC = re.compile(r"[\s\d.,\u202f\u00a0+\-\u2212]+")


def normalize_answer(a: str) -> str:
    """Forme canonique d'une réponse à UNE question : on garde le contenu, on jette la mise en forme.
      - lettre de QCM : 'B', 'b)', '(B)', 'B) Mitochondrion' -> 'b'
      - nombre : '5 472', '5,472', '72 × 76 = 5472' -> '5472'
      - texte : minuscules, ponctuation et gras retirés, espaces normalisés ('**Ouagadougou.**' -> 'ouagadougou')"""
    a = a.replace("*", "").replace("_", " ").strip().lower()
    m = re.fullmatch(r"\(?([a-e])\)?[.):]?(?:\s+.*)?", a)
    if m and (len(a) <= 3 or re.match(r"\(?[a-e]\)", a)):
        return m.group(1)
    if "=" in a:
        a = a.split("=")[-1].strip()
    if a and _NUMERIC.fullmatch(a) and any(c.isdigit() for c in a):
        a = re.sub(r"[\s,\u202f\u00a0]", "", a).replace("\u2212", "-")
        return a.rstrip(".")
    return re.sub(r"[^\w]+", " ", a).strip()


_GENERIC = {"the", "a", "an", "mount", "mt", "lake", "desert", "river", "strait", "of", "city", "sir", "dr", "st",
            "saint", "is", "was", "in", "year", "ad", "ce", "bc"}


def core_answer(a: str) -> str:
    """Version encore plus tolérante de normalize_answer, pour les réponses en texte : on enlève les mots génériques
    et on garde le dernier mot porteur de sens ('werner heisenberg' -> 'heisenberg', 'mount kilimanjaro' ->
    'kilimanjaro', 'gobi desert' -> 'gobi', 'strait of gibraltar' -> 'gibraltar'). Lettres et nombres inchangés."""
    if len(a) <= 1 or a.replace("-", "").replace(".", "").isdigit():
        return a
    words = [w for w in a.split() if w not in _GENERIC]
    return words[-1] if words else a


def parse_items(text: str) -> dict[int, str]:
    """Réponses numérotées d'un texte ('1. ...', '2) ...', '3: ...') -> {numéro: réponse normalisée}.
    Les lignes non numérotées (préambule « Sure! Here are the answers: », commentaires) sont ignorées."""
    out = {}
    for line in (text or "").splitlines():
        m = _ITEM_LINE.match(line)
        if m:
            q = int(m.group(1))
            if q not in out and 1 <= q <= 30:
                out[q] = normalize_answer(m.group(2))
    return out


def _items(texts: list[str], core: bool = False) -> np.ndarray | None:
    """Noyau question par question : k(y, y') = fraction des questions où les deux réponses donnent la MÊME
    réponse normalisée (une question absente des deux côtés compte comme identique, absente d'un seul côté
    comme différente). C'est une moyenne de noyaux « égal / pas égal », donc un noyau valide.
    Renvoie None si le prompt n'est pas une liste numérotée (moins de la moitié des réponses ont >= 2 items)."""
    parsed = [parse_items(t) for t in texts]
    if core:
        parsed = [{q: core_answer(a) for q, a in p.items()} for p in parsed]
    if sum(len(p) >= 2 for p in parsed) < max(1, len(parsed) / 2):
        return None
    qs = sorted(set().union(*parsed))
    codes = np.full((len(parsed), len(qs)), -1, dtype=np.int64)       # -1 = question sans réponse
    for j, q in enumerate(qs):
        vocab = {}
        for i, p in enumerate(parsed):
            if q in p:
                codes[i, j] = vocab.setdefault(p[q], len(vocab))
    return (codes[:, None, :] == codes[None, :, :]).mean(-1)


def _onehot(Y: np.ndarray) -> np.ndarray:
    return (Y[:, None, :] == Y[None, :, :]).all(-1).astype(float)


def kernel_block(Y: np.ndarray, kernel: str = "hamming", ngram_n: int = 3, texts: list[str] | None = None) -> np.ndarray:
    if kernel in ("items", "items_strict", "items_core"):
        if texts is None:
            raise ValueError("le noyau items a besoin des textes des réponses")
        K = _items(texts, core=(kernel == "items_core"))
        if K is not None:
            return K
        if kernel == "items":                       # prompt sans liste numérotée : n-grammes à la place
            return _ngram(Y, ngram_n)
        return np.full((len(Y), len(Y)), np.nan)    # items_strict : prompt ignoré
    if kernel == "hamming":
        return _hamming(Y)
    if kernel == "hamming_u":
        return _hamming_union(Y)
    if kernel == "ngram":
        return _ngram(Y, ngram_n)
    if kernel == "onehot":
        return _onehot(Y)
    raise ValueError(f"noyau inconnu : {kernel} (choix : {KERNELS})")


# ----------------------------------------------------------------- Gram par blocs
class Gram:
    """Blocs de noyau par prompt, calculés une fois pour un ensemble de réponses."""

    def __init__(self, ans: Answers, kernel: str = "hamming", ngram_n: int = 3):
        self.N = len(ans)
        self.blocks = []
        for p in np.unique(ans.pid):
            idx = np.where(ans.pid == p)[0]
            texts = [ans.texts[i] for i in idx] if ans.texts else None
            self.blocks.append((idx, kernel_block(ans.Y[idx], kernel, ngram_n, texts)))

    def sums(self, labels: np.ndarray, G: int):
        """labels[N] dans {-1, 0..G-1} (-1 = ignorer). Renvoie S[G,G], diag[G], n[G]."""
        S, d = np.zeros((G, G)), np.zeros(G)
        for idx, K in self.blocks:
            lab = labels[idx]
            keep = lab >= 0
            if not keep.any():
                continue
            lab, Kk = lab[keep], K[np.ix_(keep, keep)]
            E = np.zeros((len(lab), G))
            E[np.arange(len(lab)), lab] = 1.0
            S += E.T @ Kk @ E
            d += np.bincount(lab, weights=np.diag(Kk), minlength=G)
        n = np.bincount(labels[labels >= 0], minlength=G).astype(float)
        return S, d, n

    def mmd2(self, labels: np.ndarray, G: int) -> np.ndarray:
        """MMD2 stratifié par prompt : moyenne, sur les prompts, du MMD2 non biaisé de CE prompt.

        Pourquoi pas l'estimateur « poolé » de mmd2_from_gram ? Avec un plan fixe (chaque endpoint reçoit
        R réponses à CHAQUE prompt), les paires de réponses à des prompts différents (noyau 0) sont comptées
        dans n(n-1) mais n'existent pas dans le numérateur : le terme intra-endpoint est sous-estimé d'un
        facteur (R-1)P/(PR-1) < 1, et le MMD2 est biaisé vers le BAS, même quand P = Q. Le biais dépend
        de la ressemblance interne de chaque endpoint (un endpoint déterministe est plus pénalisé).
        L'estimateur par prompt est non biaisé exactement sous ce plan fixe.
        Les groupes sans paire (< 2 réponses) à un prompt sont ignorés pour ce prompt."""
        num, cnt = np.zeros((G, G)), np.zeros((G, G))
        for idx, K in self.blocks:
            lab = labels[idx]
            keep = lab >= 0
            if not keep.any():
                continue
            lab, Kk = lab[keep], K[np.ix_(keep, keep)]
            E = np.zeros((len(lab), G))
            E[np.arange(len(lab)), lab] = 1.0
            S = E.T @ Kk @ E
            d = np.bincount(lab, weights=np.diag(Kk), minlength=G)
            n = np.bincount(lab, minlength=G).astype(float)
            Dp = _per_prompt(S, d, n)
            ok = np.isfinite(Dp)
            num += np.where(ok, Dp, 0.0)
            cnt += ok
        with np.errstate(divide="ignore", invalid="ignore"):
            D = num / cnt
        np.fill_diagonal(D, 0.0)
        return D

    def cross_dissim(self, labels: np.ndarray, G: int) -> np.ndarray:
        """Distance DE SECOURS quand il n'y a qu'une réponse par (endpoint, prompt) : 1 - similarité moyenne
        entre les réponses de a et de b au même prompt, moyennée sur les prompts. Contrairement au MMD, elle
        n'est pas nulle pour deux copies du même modèle (le hasard du tirage compte), et elle mélange la
        différence de modèle avec la variabilité propre de chaque endpoint. À n'utiliser que faute de mieux."""
        return _cross_dissim_blocks(self.blocks, labels, G)


def _cross_dissim_blocks(blocks, labels, G):
    num, cnt = np.zeros((G, G)), np.zeros((G, G))
    for idx, K in blocks:
        lab = labels[idx]
        keep = lab >= 0
        if not keep.any():
            continue
        lab, Kk = lab[keep], K[np.ix_(keep, keep)]
        E = np.zeros((len(lab), G))
        E[np.arange(len(lab)), lab] = 1.0
        S = E.T @ Kk @ E
        n = np.bincount(lab, minlength=G).astype(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            Dp = 1.0 - S / np.outer(n, n)
        ok = np.isfinite(Dp)
        num += np.where(ok, Dp, 0.0)
        cnt += ok
    with np.errstate(divide="ignore", invalid="ignore"):
        D = num / cnt
    np.fill_diagonal(D, 0.0)
    return D


def _per_prompt(S: np.ndarray, d: np.ndarray, n: np.ndarray) -> np.ndarray:
    """MMD2 non biaisé DANS UN PROMPT, pour toutes les paires de groupes (NaN si un groupe a < 2 réponses
    ou aucune réponse à ce prompt)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        within = (np.diag(S) - d) / (n * (n - 1))
        return within[:, None] + within[None, :] - 2.0 * S / np.outer(n, n)


def mmd_from_sums(S: np.ndarray, d: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Matrice MMD2 non biaisée entre groupes. NaN si un groupe a moins de 2 réponses."""
    with np.errstate(divide="ignore", invalid="ignore"):
        within = (np.diag(S) - d) / (n * (n - 1))
        D = within[:, None] + within[None, :] - 2.0 * S / np.outer(n, n)
    np.fill_diagonal(D, 0.0)
    return D


def mmd_matrix(ans: Answers, kernel: str = "hamming", gram: Gram | None = None, ngram_n: int = 3) -> np.ndarray:
    """MMD2 (stratifié par prompt) entre tous les couples d'endpoints de `ans`, catégories mélangées."""
    gram = gram or Gram(ans, kernel, ngram_n)
    return gram.mmd2(ans.ep, len(ans.endpoints))


# ----------------------------------------------------------------- bruit
def noise_floor(ans: Answers, gram: Gram, B: int = 20, seed: int = 0) -> np.ndarray:
    """MMD2 entre deux moitiés aléatoires de chaque endpoint, coupées À L'INTÉRIEUR de chaque
    prompt (mêmes prompts des deux côtés). Renvoie un tableau [B, endpoints] (NaN si impossible,
    par exemple avec 1 seule réponse par prompt)."""
    rng = np.random.default_rng(seed)
    E = len(ans.endpoints)
    groups = {}
    for i, key in enumerate(zip(ans.ep, ans.pid)):
        groups.setdefault(key, []).append(i)
    groups = [(e, np.array(ix)) for (e, _), ix in groups.items()]
    out = np.full((B, E), np.nan)
    for b in range(B):
        labels = np.full(len(ans), -1, dtype=np.int64)
        for e, ix in groups:
            h = len(ix) // 2
            if h == 0:
                continue
            perm = rng.permutation(ix)
            labels[perm[:h]] = 2 * e
            labels[perm[h:2 * h]] = 2 * e + 1
        D = gram.mmd2(labels, 2 * E)
        out[b] = [D[2 * e, 2 * e + 1] for e in range(E)]
    return out


def noise_stats(ans: Answers, gram: Gram, B: int = 20, seed: int = 0, half_to_full: float = 0.5):
    """Moyenne et écart-type du bruit, ramenés à la taille complète.

    Les moitiés ont n/2 réponses ; pour l'estimateur non biaisé sous H0, moyenne et écart-type
    décroissent à peu près en 1/n, d'où le facteur 0.5 (APPROXIMATION : à vérifier sur les ref-*).
    On agrège sur les endpoints par la médiane (robuste à un endpoint atypique)."""
    v = noise_floor(ans, gram, B, seed)
    if np.isnan(v).all():
        return np.nan, np.nan
    mu = np.nanmedian(np.nanmean(v, axis=0)) * half_to_full
    sd = np.nanmedian(np.nanstd(v, axis=0)) * half_to_full
    return float(mu), float(max(sd, 1e-12))


# ----------------------------------------------------------------- profils par catégorie
def _offdiag_finite(D: np.ndarray) -> bool:
    return bool(np.isfinite(D[~np.eye(len(D), dtype=bool)]).all()) if len(D) > 1 else True


def robust_scale(D: np.ndarray):
    """(centre, échelle) robustes des distances hors diagonale : médiane et 1,4826 x MAD."""
    v = D[~np.eye(len(D), dtype=bool)]
    v = v[np.isfinite(v)]
    if v.size == 0:
        return 0.0, 1.0
    mu = float(np.median(v))
    sd = float(1.4826 * np.median(np.abs(v - mu)))
    if sd <= 1e-12:
        sd = float(v.std()) if v.std() > 1e-12 else 1.0
    return mu, sd


def category_profiles(ans: Answers, kernel: str = "hamming", B: int = 20, seed: int = 0, ngram_n: int = 3):
    """Pour chaque catégorie c : la matrice de distances brute D[c] et sa version normalisée
        z[c] = (D[c] - centre_c) / échelle_c
    Mode normal (>= 4 réponses par (endpoint, prompt)) : D = MMD2 par prompt, centre/échelle = plancher de bruit.
    Modes dégradés (pour obtenir un résultat malgré tout) :
      - 2 ou 3 réponses : D = MMD2, mais échelle robuste des distances (pas de plancher de bruit) ;
      - 1 réponse      : D = distance croisée (Gram.cross_dissim) + échelle robuste.
    Renvoie (catégories, D [C,E,E], z [C,E,E], {cat: (centre, échelle)}, {cat: mode})."""
    cats = [c for c in ans.categories if (ans.cat == ans.categories.index(c)).any()]
    E = len(ans.endpoints)
    D, Z, noise, modes = np.zeros((len(cats), E, E)), np.zeros((len(cats), E, E)), {}, {}
    for k, c in enumerate(cats):
        sub = ans.only_category(c)
        g = Gram(sub, kernel, ngram_n)
        Dk = g.mmd2(sub.ep, E)
        mode = "MMD + bruit"
        if np.isnan(Dk[~np.eye(E, dtype=bool)]).all() and all(np.isnan(K).all() for _, K in g.blocks):
            D[k], Z[k] = np.nan, np.nan
            noise[c], modes[c] = (np.nan, np.nan), "ignorée (pas de liste numérotée)"
            continue
        if not _offdiag_finite(Dk):
            Dk, mode = g.cross_dissim(sub.ep, E), "croisé + échelle robuste"
            mu, sd = robust_scale(Dk)
        else:
            mu, sd = noise_stats(sub, g, B, seed + k)
            if not (np.isfinite(mu) and np.isfinite(sd) and sd > 1e-12):
                mu, sd = robust_scale(Dk)
                mode = "MMD + échelle robuste"
        D[k] = Dk
        noise[c], modes[c] = (mu, sd), mode
        Z[k] = (Dk - mu) / sd
        np.fill_diagonal(Z[k], 0.0)
    return cats, D, Z, noise, modes


def summarize(Z: np.ndarray, how: str = "mean") -> np.ndarray:
    """[C,E,E] -> [E,E]. 'mean' : écarts diffus ; 'max' : écart concentré dans une catégorie
    (ex. LoRA spécialisé) ; 'median' : robuste à une catégorie bruitée."""
    f = {"mean": np.nanmean, "max": np.nanmax, "median": np.nanmedian}[how]
    M = f(Z, axis=0)
    M = (M + M.T) / 2
    np.fill_diagonal(M, 0.0)
    return M

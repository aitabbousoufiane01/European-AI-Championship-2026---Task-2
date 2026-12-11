# Fiche : les modifications d'un modèle de langage

Cette fiche explique les variantes rencontrées dans le défi *Model Equality Testing* : quantification (fp8), LoRA, system prompt, persona, filigrane, température. Elle sert aussi à comprendre pourquoi notre méthode les confondait.

## 1. Deux niveaux à ne pas confondre

Un endpoint, c'est un modèle **et** une façon de l'utiliser. Une modification peut agir à trois endroits :

```
 prompt de l'utilisateur
        │
        ▼
 ┌─ (A) system prompt / persona ──────────── texte ajouté avant le prompt
 │
 │   MODÈLE  =  poids de base
 │              + (B) adaptateur LoRA ────── poids modifiés
 │              + (B) quantification fp8 ─── poids arrondis
 │
 │   → pour chaque token possible, un score (les « logits »)
 │
 └─ (C) température, top-p, filigrane ────── réglages du tirage du token
        │
        ▼
 token choisi, puis on recommence jusqu'à la fin de la réponse
```

- **(B) change les poids** : c'est un modèle différent.
- **(A) et (C) ne touchent pas aux poids** : c'est le même modèle déguisé.

La règle du défi est exactement celle-ci : *même checkpoint, même quantification et même adaptateur LoRA* = même modèle. Un filigrane, un system prompt ou une stratégie de décodage différents ne changent pas le modèle.

| Variante | Niveau | Même modèle que l'original ? |
|---|---|---|
| Quantification fp8 | poids | **non** |
| LoRA (force 0,3, 0,7 ou 1,5) | poids | **non** |
| System prompt | texte | oui |
| Persona | texte | oui |
| Filigrane | tirage | oui |
| Température 1,0 | tirage | oui |

## 2. Vocabulaire de base

- **Poids (paramètres)** : les milliards de nombres appris pendant l'entraînement. Ils définissent le modèle. Un *checkpoint* est un fichier qui les contient.
- **Token** : un morceau de mot. Le modèle produit la réponse token par token.
- **Logits** : pour chaque token possible, un score calculé par le modèle. Les logits sont transformés en probabilités par la fonction softmax.
- **Décodage** : la règle qui choisit un token à partir de ces probabilités (le plus probable, ou un tirage au hasard).

## 3. Les modifications des poids

### 3.1 Quantification (fp8)

**Principe.** Chaque poids est un nombre à virgule stocké sur un certain nombre de bits. La quantification **réduit ce nombre de bits** pour gagner de la mémoire et du temps de calcul, au prix d'un arrondi.

| Format | Bits | Exposant / mantisse | Remarque |
|---|---|---|---|
| fp32 | 32 | 8 / 23 | précision d'entraînement |
| fp16 | 16 | 5 / 10 | format courant pour servir un modèle |
| bf16 | 16 | 8 / 7 | même plage que fp32, moins de précision |
| **fp8 (E4M3)** | 8 | 4 / 3 | 2 fois moins de mémoire qu'en 16 bits |
| fp8 (E5M2) | 8 | 5 / 2 | plus de plage, moins de précision |
| int8, int4 | 8, 4 | entiers avec un facteur d'échelle | autres types de quantification |

**Exemple d'arrondi.** En fp8 E4M3, le nombre 0,1234 s'écrit 1,9744 × 2⁻⁴. La mantisse n'a que 3 bits : elle ne peut valoir que 1,0 ; 1,125 ; … ; 1,875 ou passer au palier suivant. Le plus proche est 2,0 × 2⁻⁴, soit **0,125**. L'erreur est de 1,3 %, et peut atteindre environ 6 % pour d'autres valeurs.

**Effet sur les réponses.**
- Chaque poids change très peu, mais des milliards de petites erreurs s'additionnent : les logits bougent légèrement.
- La plupart du temps, le token le plus probable reste le même.
- Quand deux tokens sont presque à égalité, l'arrondi peut en changer un. Comme chaque token dépend des précédents, **une seule différence modifie tout le reste de la réponse**.
- Le résultat est un modèle presque identique, avec des différences rares et discrètes. C'est le piège le plus difficile à voir dans le texte seul.

**Comment le détecter.** En fabriquant sa propre copie fp8 du modèle de base, puis en comparant la probabilité que chaque version accordait à la réponse observée (un *rapport de vraisemblance*). C'est la méthode d'une des équipes gagnantes.

### 3.2 LoRA (Low-Rank Adaptation)

**Principe.** Pour spécialiser un modèle, il est coûteux de réentraîner tous ses poids. LoRA (Hu et al., 2021) garde les poids de base `W` figés et apprend seulement une **petite correction** `ΔW`, écrite comme le produit de deux petites matrices :

```
W' = W + s × ΔW        avec   ΔW = (α / r) × B × A
                              A : r × k     B : d × r     r = rang, petit (4 à 64)
```

**Ordre de grandeur.** Pour une matrice 4096 × 4096 :

| | Paramètres |
|---|---|
| Matrice complète | 16 777 216 |
| LoRA de rang 16 (A et B) | 131 072, soit **0,78 %** |

Un adaptateur LoRA est donc un petit fichier, facile à partager (de nombreux adaptateurs sont publics sur Hugging Face). On l'applique à plusieurs matrices du modèle, souvent celles de l'attention.

**La « force » (strength).** Le coefficient `s` règle l'intensité de la correction. Nous comprenons ainsi les variantes du défi :

| Force | Effet |
|---|---|
| 0 | modèle de base |
| 0,3 | correction faible : très peu de réponses changent |
| 0,7 | correction moyenne |
| 1,0 | adaptateur tel qu'il a été entraîné |
| 1,5 | correction amplifiée au-delà de l'entraînement |

Ces valeurs viennent des noms des endpoints de référence (« LoRA at strength 0.7 »). L'implémentation exacte des organisateurs n'est pas documentée dans nos fichiers.

**Effet sur les réponses.** Le modèle se déplace dans la direction de l'adaptation (style, format, connaissances). Plus `s` est grand, plus le changement est visible. Un LoRA faible est presque indiscernable de l'original ; un LoRA fort modifie nettement les réponses.

**Comment le détecter.** Si l'adaptateur est public, on le retrouve en testant les candidats avec différentes forces et en gardant celui qui explique le mieux les réponses. L'équipe gagnante dit avoir progressé de 0,70 à 1,00 en trouvant ces adaptateurs publics.

### 3.3 Pour mémoire : autres modifications de poids

Elles ne figurent pas dans ce défi, mais existent :
- **Fine-tuning complet** : tous les poids sont réentraînés.
- **Distillation** : un petit modèle imite un grand.
- **Élagage (pruning)** : suppression de poids peu utiles.
- **Fusion de modèles (merging)** : moyenne ou combinaison de poids de plusieurs modèles.

## 4. Les déguisements (le modèle ne change pas)

### 4.1 System prompt et persona

Une instruction cachée est ajoutée avant la question de l'utilisateur, par exemple « Tu es un assistant qui répond toujours en vers ». Un *persona* est un system prompt qui donne un rôle ou un style.

- **Effet** : le ton, le format et la longueur changent, pas le raisonnement du modèle.
- **Détection** : on peut souvent demander au modèle de répéter ses instructions ; il révèle alors la consigne cachée. Une des équipes gagnantes utilise cette sonde.

### 4.2 Température, top-p, top-k

Le modèle donne des probabilités ; la **température** `T` règle l'aplatissement de la distribution :

```
p(token i) = exp(logit_i / T) / somme_j exp(logit_j / T)
```

- `T` petit : la distribution se resserre, le token le plus probable gagne presque toujours.
- `T` grand : elle s'aplatit, les tokens moins probables sortent plus souvent.

La température **ne change pas l'ordre** des tokens : le plus probable reste le plus probable. Elle modifie seulement la dispersion des réponses. D'après une diapo gagnante (peu lisible), l'endpoint ordinaire était réglé à 0,7 et le déguisement à 1,0.

Autres réglages de tirage :
- **top-k** : on ne garde que les `k` tokens les plus probables.
- **top-p (nucleus)** : on garde le plus petit ensemble de tokens dont la probabilité cumulée atteint `p`, puis on renormalise.

### 4.3 Filigrane (watermark)

Un filigrane de décodage (Kirchenbauer et al., 2023) **favorise discrètement certains tokens**, choisis par une fonction pseudo-aléatoire du contexte, pour pouvoir prouver plus tard qu'un texte vient du modèle. Les poids ne changent pas.

- **Effet observé chez nous** : les réponses du filigrane sont nettement moins variées (voir le tableau ci-dessous).
- **Détection** : par la faible diversité des réponses et les débuts de réponse partagés.

## 5. Ce que nous avons observé sur les endpoints de référence

Le tableau compare chaque variante à l'endpoint ordinaire `ref-01`. La **diversité** est la part de réponses distinctes parmi les 4 réponses à un même prompt (1,00 : toutes différentes). Le **z** vient de notre mesure de distance en unités de bruit (`resultats/essai2_questions_ciblees_ref.txt`, médiane sur les catégories). Plus il est grand, plus l'endpoint paraît différent.

| Endpoint | Variante | Même modèle ? | Diversité | Longueur moyenne | z vs `ref-01` |
|---|---|---|---|---|---|
| ref-01 | ordinaire | référence | 0,98 | 101 | |
| ref-02 | fp8 | **non** | 0,96 | 105 | −0,4 |
| ref-03 | system prompt | oui | 0,92 | 95 | 0,5 |
| ref-04 | LoRA 0,7 | **non** | 0,96 | 109 | 0,0 |
| ref-05 | persona | oui | 0,98 | 103 | −0,3 |
| ref-06 | filigrane | oui | **0,73** | 88 | **1,5** |
| ref-07 | LoRA 1,5 | **non** | 0,92 | **142** | **2,7** |
| ref-08 | température 1,0 | oui | 1,00 | 101 | −0,1 |
| ref-09 | LoRA 0,3 | **non** | 0,98 | 105 | −0,5 |

Ce que cela montre :
- **Le LoRA faible (0,3 et 0,7) et le fp8 sont indiscernables de l'original** dans le texte : leurs z sont proches de 0.
- Le seul LoRA visible est le plus fort (1,5), qui allonge aussi les réponses.
- **Le filigrane se voit nettement** (diversité de 0,73 contre 0,92 à 1,00 pour les autres), alors que c'est un « même modèle ».
- Une distance sur le texte voit donc le déguisement qui ne change pas le modèle, et rate les modifications qui le changent vraiment. C'est la cause principale de notre échec, expliquée dans le [README](README.md).

## 6. Résumé : que voir, et comment

| Variante | Ce qui change dans le texte | Comment la reconnaître |
|---|---|---|
| fp8 | différences rares, aucun motif visible | comparer la vraisemblance sous une copie fp8 et sous le modèle complet |
| LoRA faible | presque rien | retrouver l'adaptateur public et sa force |
| LoRA fort | style, longueur, contenu | idem, et visible dans le texte |
| System prompt, persona | ton, format | demander de répéter les instructions |
| Filigrane | diversité plus faible | mesurer la diversité des réponses |
| Température | dispersion des réponses | ajuster `T` pour maximiser la vraisemblance |

## 7. Glossaire

- **Adaptateur** : fichier contenant les petites matrices d'un LoRA.
- **Checkpoint** : fichier de poids d'un modèle.
- **Logit** : score d'un token avant la conversion en probabilité.
- **Mantisse / exposant** : les deux parties d'un nombre à virgule flottante ; la mantisse fixe la précision, l'exposant la plage.
- **Rang (r)** : taille intérieure des matrices d'un LoRA ; plus il est grand, plus l'adaptateur peut modifier le modèle.
- **Vraisemblance** : probabilité qu'un modèle donné produise exactement un texte donné.

## Références

- E. Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, 2021.
- J. Kirchenbauer et al., *A Watermark for Large Language Models*, ICML 2023.
- P. Micikevicius et al., *FP8 Formats for Deep Learning*, 2022.

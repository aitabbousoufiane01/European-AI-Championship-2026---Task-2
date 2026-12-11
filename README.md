# Model Equality Testing : quels endpoints servent le même modèle ?

Projet réalisé pendant un hackathon IA. **Notre score : 0,3. Premier du leaderboard : 1,0.**

Ce dépôt explique ce que nous avons construit, pourquoi cela n'a pas suffi et ce que nous en avons appris.

## Le problème

33 endpoints d'API (`ep-01` à `ep-33`) répondent à nos prompts. Certains servent le même modèle, d'autres non. Il faut retrouver, pour chaque paire, si c'est le même modèle, en ne voyant **que le texte des réponses**, avec un budget de 100 réponses par endpoint.

La difficulté vient de deux effets opposés :

| Type de variante | Exemples | Réponse attendue |
|---|---|---|
| **Déguisement** : le texte change, pas le modèle | system prompt, persona, filigrane (watermark), température 1.0 | « même modèle » |
| **Piège** : le modèle change, parfois très peu | quantification fp8, LoRA de force 0,3 / 0,7 / 1,5 | « modèle différent » |

Le score est un MCC sur les paires d'endpoints (10 % pour la famille, 90 % pour le modèle exact). 0 correspond au hasard, 1 à un résultat parfait.

Pour nous entraîner, les organisateurs fournissaient 9 endpoints de référence (`ref-01` à `ref-09`) avec leurs réponses correctes, servis par un autre modèle, plus petit.

## Notre approche

1. **Des prompts ciblés.** Après une première série de 50 prompts généraux, nous sommes passés à 12 prompts ciblés (calcul, QCM, faits, traduction, code, suite de texte), posés 4 fois chacun.
2. **Une distance entre endpoints.** Nous utilisons le *Maximum Mean Discrepancy* (MMD), d'après Gao et al., *Model Equality Testing* (ICLR 2025), calculé prompt par prompt pour éviter un biais de l'estimateur global.
3. **Plusieurs noyaux de similarité** : Hamming, n-grammes, et un noyau « question par question » qui extrait chaque réponse numérotée et ignore la mise en forme.
4. **Une mesure du bruit** : la distance entre deux moitiés d'un même endpoint sert d'unité (score z).
5. **Un regroupement hiérarchique** : d'abord en 3 familles, puis en modèles dans chaque famille.
6. **D'autres signaux**, pour vérifier la première méthode : tests de permutation question par question, et « empreinte d'erreurs » (deux modèles identiques devraient faire les mêmes erreurs rares).

### Le calcul, pas à pas

Ces étapes sont celles du script `final_ep.py`, qui a produit notre dernière soumission. Le schéma complet est dans [ARCHITECTURE.md](ARCHITECTURE.md).

**Étape 1 : transformer chaque réponse en une liste de réponses normalisées.**
Les prompts demandent des réponses numérotées (« 1. … », « 2. … »). Nous extrayons chaque ligne numérotée, puis nous retirons la mise en forme : une lettre de QCM devient une lettre minuscule, un nombre perd ses espaces et ses virgules, un texte perd sa ponctuation et ses majuscules. Seuls les prompts qui produisent une telle liste (calcul, faits, QCM, soit 6 prompts sur 12) sont utilisés.

**Étape 2 : mesurer la ressemblance entre deux réponses au même prompt.**
La similarité est la part des questions pour lesquelles les deux réponses donnent la même valeur normalisée. Par exemple :

```
Réponse a :  1. 72 × 76 = 5 472     Réponse b :  1. 5472
             2) B) Mitochondrion                 2. C
             3: Mount Kilimanjaro.               3. Kilimanjaro

normalisées  a = {1: 5472, 2: b, 3: mount kilimanjaro}
             b = {1: 5472, 2: c, 3: kilimanjaro}
similarité   = 1/3   (seule la question 1 coïncide)
```

Une variante plus tolérante, utilisée pour séparer les modèles, ne garde que le dernier mot utile d'un texte (`mount kilimanjaro` devient `kilimanjaro`). La similarité de l'exemple passe alors à 2/3.

**Étape 3 : calculer la distance entre deux endpoints.**
Pour deux endpoints a et b, on prend leurs 4 réponses à chaque prompt et on calcule, prompt par prompt :

```
MMD²(a, b) = similarité moyenne entre deux réponses de a
           + similarité moyenne entre deux réponses de b
           − 2 × similarité moyenne entre une réponse de a et une de b
```

Les comparaisons d'une réponse avec elle-même sont exclues. La distance finale est la moyenne de ces valeurs sur les prompts utilisés. Elle vaut environ 0 si les deux endpoints répondent de la même façon, et peut être légèrement négative à cause du hasard. Le calcul donne une matrice 33 × 33.

**Étape 4 : séparer les familles.**
On applique un regroupement hiérarchique (liaison moyenne) à cette matrice, avec la similarité stricte. Nous avons fixé le nombre de familles à 3, ce qui donne 3 familles de 11 endpoints (A, B et C). C'est un choix manuel : sur une analyse plus ancienne et moins fiable, la détection automatique en trouvait 2.

**Étape 5 : séparer les modèles dans chaque famille.**
Chaque famille est traitée séparément, avec la similarité tolérante, ce qui donne une matrice 11 × 11. Pour savoir si une distance est grande, il faut connaître le bruit :

1. Pour chaque endpoint, on coupe au hasard ses 4 réponses à chaque prompt en deux groupes de 2, et on calcule le MMD² entre les deux groupes. Ces deux moitiés viennent du même endpoint : la valeur obtenue ne mesure que le hasard.
2. On répète ce tirage 60 fois. La moyenne μ et l'écart-type σ sont pris sur les tirages, puis on garde la médiane sur les endpoints. Les deux sont multipliés par 0,5 pour passer de demi-échantillons à l'échantillon complet. Cette correction est une approximation.
3. Chaque distance devient un score `z = (distance − μ) / σ`, exprimé en écarts-types de bruit.

Un nouveau regroupement hiérarchique fusionne ensuite les endpoints tant que leur distance moyenne reste inférieure à z = 3. Chaque groupe obtenu est un modèle.

**Étape 6 : écrire le CSV.**
Les familles reçoivent une lettre et les modèles un numéro dans leur famille (`A1`, `A2`, `B1`…). Le résultat est un fichier de 33 lignes `endpoint,family,model`.

**Ce que cela donne :** 6 modèles au total. La famille A en contient 2 (10 endpoints et 1 seul), la famille B 3 (9, 1 et 1) et la famille C un seul (11 endpoints).

## Résultats sur les endpoints de référence

| Essai | MCC |
|---|---|
| 50 prompts généraux, 1 réponse par prompt | 0,26 |
| 18 combinaisons de découpage, noyau et résumé (réglées et mesurées sur les mêmes données) | 0,00 à 0,50 |
| 12 prompts ciblés, 4 réponses par prompt | 0,29 |
| Tests de permutation (χ²), seuil z = 3 | 0,02 |
| Empreinte d'erreurs, meilleur seuil | 0,12 |
| **Noyau de Hamming, seuil réglé sur une moitié des prompts et mesuré sur l'autre** | **0,00** |

La dernière ligne est la plus importante : un seuil réglé sur certains prompts ne fonctionne plus sur d'autres (0,002 en moyenne sur 10 tirages, contre 0,18 quand on règle et mesure sur les mêmes). Cela suggère que nos meilleurs chiffres venaient en bonne partie du surajustement.

## Pourquoi cela n'a pas marché

**1. Nous mesurions la différence de texte, pas la différence de modèle.**
C'est la cause principale. Le filigrane, qui ne change pas le modèle, était l'endpoint le *plus éloigné* de tous : jusqu'à 8,8 unités de bruit. À l'inverse, la version quantifiée fp8, qui est un modèle différent, était indiscernable de l'original (−0,4). Aucun seuil sur une seule distance ne peut ranger ces deux cas correctement.

**2. Trop peu de données pour des écarts aussi faibles.**
4 réponses par prompt, soit 48 réponses par endpoint dans les données conservées, pour un budget de 100. Le script final n'en exploite que la moitié : il ignore les 6 prompts dont les réponses ne sont pas des listes numérotées (code, traduction, suite de texte). Un LoRA de faible force modifie rarement une réponse : il faut beaucoup d'essais, sur des questions où le modèle hésite, pour le voir.

**3. Un réglage qui ne se transférait pas.**
Le seul jeu étiqueté comptait 9 endpoints d'un modèle plus petit. Un seuil réglé dessus n'avait pas la même signification sur les 33 endpoints notés.

**4. Un seuil final non validé.**
La dernière soumission générée utilise le seuil z = 3, choisi par convention statistique. Sur les références, la variante testable la plus proche (même noyau, calibré par permutation) n'obtenait que 0,02 à ce seuil. Nous n'avons pas mesuré le script final lui-même sur les références.

**5. Des groupes mal équilibrés.**
La dernière soumission générée place par exemple les 11 endpoints d'une famille dans un seul modèle. Si leur structure ressemble à celle des références, des pièges y sont confondus avec l'original, ce que nous ne pouvons pas vérifier sans les réponses correctes.

## Ce qu'ont fait les équipes gagnantes

Ce résumé vient de deux diapos présentées par des équipes gagnantes (score public 1,00). Nous n'avons pas reproduit leur méthode, et l'une des diapos n'est que partiellement lisible.

**L'idée clé : comparer chaque endpoint à des modèles connus, et non les endpoints entre eux.** Les modèles de base étant publics, on peut les faire tourner en local et calculer, token par token, la probabilité que chacun avait d'écrire exactement la réponse observée :

```
score(réponse | modèle) = somme des log P(token | tokens précédents)
```

Le modèle qui explique le mieux les réponses d'un endpoint est le plus probable.

| Variante à reconnaître | Méthode présentée |
|---|---|
| Famille | le modèle de base qui obtient le meilleur score |
| System prompt, persona | demander à l'endpoint de répéter ses instructions |
| Température, top-p | les ajuster pour maximiser le score avec les poids publics |
| Filigrane | réponses très peu variées, débuts de réponse partagés |
| Quantification fp8 | construire une copie fp8 et comparer sa vraisemblance à celle du modèle complet |
| LoRA | tester des adaptateurs publics de Hugging Face en ajustant leur force |

L'une des équipes indique que trouver les adaptateurs LoRA publics l'a fait passer de 0,70 à 1,00. L'autre résume son principe ainsi : chaque décision repose sur un fait vérifié sur un endpoint, pas sur un seuil ajusté sur le leaderboard.

**Ce que nous en retenons :**

- Nous demandions « A ressemble-t-il à B ? ». La bonne question était « quel modèle a produit A ? ».
- Avant de construire une statistique, chercher ce qui est public (modèles, adaptateurs) et qui réduit le problème à quelques candidats.
- Traiter chaque type de variante avec son propre test.
- La diversité des réponses et la demande de répéter les instructions figuraient dans nos idées, mais notre dernière soumission n'utilise ni l'une ni l'autre.

## Ce que nous ferions différemment

Ce sont des pistes, que nous n'avons pas validées :

- **Noter les réponses avec les modèles candidats en local**, comme les équipes gagnantes, au lieu de comparer les textes entre eux.
- **Détecter chaque déguisement séparément** avant de comparer : le filigrane réduit par exemple la diversité des réponses.
- **Chercher le grand groupe des copies déguisées** du modèle de base et isoler les rares intrus, au lieu de regrouper à l'aveugle.
- **Choisir les prompts pour leur pouvoir de discrimination**, mesuré sur les références, et utiliser tout le budget.
- **Combiner plusieurs signaux** (distance, diversité, longueur, erreurs) au lieu d'une seule distance.
- **Valider sur des prompts non utilisés pour le réglage dès le premier jour.** Nous avons écrit ce test (`robustness.py`) : il devrait guider les choix, avant toute soumission.

## Organisation du dépôt

Le flux de données, des prompts au CSV de soumission, est schématisé dans [ARCHITECTURE.md](ARCHITECTURE.md).

```
méthode 1/
  src/          code
  data/         réponses collectées (ep- : 1584, ref- : 432)
  prompts/      prompts posés aux endpoints
  resultats/    journaux d'essais et soumissions (v1, v2, v3 = la dernière)
```

| Fichier dans `src/` | Rôle |
|---|---|
| `data.py`, `prompts.py` | chargement, tokenisation, catégories |
| `stats.py` | noyaux, MMD, plancher de bruit |
| `cluster.py` | regroupement et score MCC |
| `final_ep.py` | analyse qui produit la soumission finale |
| `itemtests.py` | tests de permutation question par question |
| `fingerprint.py` | empreinte d'erreurs rares |
| `run.py`, `robustness.py` | réglage du seuil et validation |
| `collect_ref.py`, `collect_ep.py` | collecte des réponses, avec garde-fou sur le budget |
| `check_signals.py`, `inspect_api.py` | recherche d'autres signaux dans l'API |
| `synthetic.py` | faux endpoints pour tester sans serveur |

Quatre fichiers de `src/` viennent du kit de départ des organisateurs, avec des chemins adaptés à cette organisation :

| Fichier du kit | Rôle |
|---|---|
| `query_reference.py` | interroge les endpoints de référence (`ref-`), sans limite de requêtes |
| `task_template.py` | interroge les endpoints notés (`ep-`) dans la limite du budget |
| `score_practice.py` | calcule le MCC d'un CSV sur les endpoints de référence |
| `submission.py` | envoie un CSV au serveur et affiche le score |

## Reproduire les analyses

Aucune clé d'API n'est nécessaire : les réponses sont déjà dans `data/`.

```powershell
python -m pip install -r requirements.txt
```

```powershell
cd "méthode 1"
```

Régénérer la dernière soumission :

```powershell
python src/final_ep.py
```

Tests de permutation sur les références :

```powershell
python src/itemtests.py ref --answers data/pool_answers.jsonl --stat chi2
```

Validation sur des prompts non utilisés pour le réglage :

```powershell
python src/robustness.py --answers data/pool_answers.jsonl --truth data/practice_answers.csv --trials 10
```

Classer les endpoints de référence, puis noter le résultat :

```powershell
python src/run.py ref --answers data/pool_answers.jsonl --truth data/practice_answers.csv --summary median
```

```powershell
python src/score_practice.py resultats/ref_guess.csv
```

## Interroger le serveur

Ces commandes demandent la clé de l'équipe et un serveur du hackathon encore en ligne.

```powershell
$env:MODEL_EQUALITY_API_KEY = "<clé de l'équipe>"
```

Interroger les endpoints de référence avec `query_reference.py` (prompts de `prompts/ep_prompts.jsonl`, réponses ajoutées à `data/reference_answers.jsonl`) :

```powershell
python src/query_reference.py
```

Envoyer une soumission au serveur :

```powershell
python src/submission.py resultats/soumission_v3.csv
```

Les scripts `collect_ref.py`, `collect_ep.py` et `inspect_api.py` lisent la clé dans la variable `API_KEY`.

## Référence et crédits

- Kit de départ et endpoints : [SprintML/model_equality](https://huggingface.co/datasets/SprintML/model_equality/tree/main)
- I. Gao, P. Liang, C. Guestrin, *Model Equality Testing: Which Model Is This API Serving?*, ICLR 2025

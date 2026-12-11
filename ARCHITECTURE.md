# Architecture : des prompts au CSV de soumission

Flux de données de la dernière soumission (`resultats/soumission_v3.csv`). Les chemins sont relatifs au dossier `méthode 1/`.

**Légende :** bleu = fichier, gris = traitement, jaune = donnée en mémoire, rouge = écarté par le pipeline final.

```mermaid
flowchart TD
    %% ---------------- collecte
    subgraph COLLECTE["1. Collecte"]
        POOL[/"prompts/prompts_pool.jsonl<br/>43 prompts candidats : {id, prompt}"/]
        PROMPTS[/"prompts/ep_prompts.jsonl<br/>12 prompts retenus<br/>id = catégorie__numéro"/]
        COLLECT["src/collect_ep.py + task_template.query()<br/>rôle : interroger le serveur, respecter le budget<br/>12 prompts × 4 répétitions × 33 endpoints"]
        API(("Serveur du hackathon<br/>ep-01 … ep-33"))
        ANSWERS[/"data/answers.jsonl<br/>1584 lignes : {endpoint, id, repeat, prompt, response}"/]
    end

    %% ---------------- préparation
    subgraph PREPA["2. Préparation (src/data.py)"]
        LOAD["load_answers()<br/>JSONL → liste de dictionnaires, filtre 'ep-'"]
        BUILD["build_answers()<br/>noms → indices : endpoint, prompt, catégorie"]
        ANS[("Objet Answers, 1584 lignes<br/>ep[N], pid[N], cat[N], texts[N]")]
        Y["Y : texte → codes de caractères<br/>matrice 1584 × 223, remplie par PAD = -1<br/>non utilisée par les noyaux 'items'"]
    end

    %% ---------------- conversion du texte
    subgraph NOYAU["3. Texte → similarité (src/stats.py)"]
        PARSE["parse_items() + normalize_answer()<br/>'1. 5 472' → {1: '5472'}<br/>'2) B) Mitochondrion' → {2: 'b'}"]
        FILTRE{"Réponses sous forme<br/>de liste numérotée ?"}
        IGNORE["code, suite_texte, traduction<br/>6 prompts ignorés"]
        GRAM["Gram : un bloc 132 × 132 par prompt<br/>K[i,j] = part des questions avec la même réponse<br/>6 prompts utilisés : calcul, faits, qcm"]
    end

    %% ---------------- familles
    subgraph FAM["4. Familles (noyau items_strict)"]
        DALL["Gram.mmd2() : MMD² par prompt, puis moyenne<br/>matrice de distances D, 33 × 33"]
        CLF["cluster() : regroupement hiérarchique moyen<br/>nombre imposé : 3 familles de 11 endpoints"]
    end

    %% ---------------- modèles
    subgraph MOD["5. Modèles, famille par famille (noyau items_core)"]
        CORE["core_answer() en plus<br/>'mount kilimanjaro' → 'kilimanjaro'"]
        D2["Gram.mmd2()<br/>distances D, 11 × 11"]
        BRUIT["noise_floor() : 60 découpages<br/>4 réponses → 2 + 2 du même endpoint<br/>donne le bruit : moyenne μ, écart-type σ"]
        Z["Z = (D − μ) / σ<br/>distances en unités de bruit"]
        CLM["cluster() avec seuil z = 3<br/>au-delà : modèles différents"]
    end

    %% ---------------- sortie
    subgraph SORTIE["6. Sortie (src/final_ep.py + cluster.py)"]
        LAB["Indices → étiquettes<br/>famille 0 → A, modèle 0 → A1"]
        CSV[/"resultats/soumission_v3.csv<br/>33 lignes : endpoint, family, model"/]
        SUB["src/submission.py<br/>envoie le CSV"]
        SCORE(("Score MCC<br/>10 % famille, 90 % modèle"))
    end

    POOL -->|sélection| PROMPTS
    PROMPTS --> COLLECT
    COLLECT <-->|prompt / réponse texte| API
    COLLECT --> ANSWERS
    ANSWERS --> LOAD --> BUILD --> ANS
    BUILD -.-> Y
    ANS -->|textes bruts| PARSE --> FILTRE
    FILTRE -->|non| IGNORE
    FILTRE -->|oui| GRAM
    GRAM --> DALL --> CLF
    GRAM --> CORE
    CLF -->|membres de chaque famille| CORE
    CORE --> D2 --> Z
    CORE --> BRUIT --> Z
    Z --> CLM --> LAB
    CLF -->|famille| LAB
    LAB --> CSV --> SUB --> SCORE

    classDef fichier fill:#dbeafe,stroke:#1d4ed8,color:#0b1f4d
    classDef calcul fill:#f1f5f9,stroke:#475569,color:#0f172a
    classDef memoire fill:#fef9c3,stroke:#a16207,color:#3f2d04
    classDef ecarte fill:#fee2e2,stroke:#b91c1c,color:#4c0519

    class POOL,PROMPTS,ANSWERS,CSV fichier
    class COLLECT,LOAD,BUILD,PARSE,FILTRE,CLF,CORE,BRUIT,CLM,LAB,SUB,API,SCORE calcul
    class ANS,GRAM,DALL,D2,Z memoire
    class Y,IGNORE ecarte
```

Les scripts de validation sur les endpoints `ref-` (`run.py`, `itemtests.py`, `fingerprint.py`, `robustness.py`) ne figurent pas dans ce schéma : ils ne participent pas à la production du CSV.

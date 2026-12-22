# Module MetaLIMEN (Meta-Latent Intent Meta-Emergent Nexus)

## Vue d'ensemble

MetaLIMEN constitue le **point de départ intentionnel** du système, définissant les intentions d'apprentissage pré-linguistiques qui guideront toute la construction du système. Il résout le paradoxe bootstrap en utilisant des embeddings simples pour encoder des objectifs conceptuels de haut niveau avant toute compréhension linguistique complexe.

## Objectifs

1. **Définition intentions pré-linguistiques** : Encoder des objectifs d'apprentissage sans base linguistique complexe
2. **Espace méta-intentionnel** : Créer un espace conceptuel simple pour organiser les intentions
3. **Guidance SFT** : Orienter l'apprentissage linguistique selon les intentions définies
4. **Bootstrap résolution** : Permettre la définition d'intentions avant capacités linguistiques

## Position dans le Pipeline

```
**MetaLIMEN** → SFT_Guided → FullLIMEN → [ICM, RND, Transformer², MCTS] → Conceptual-GRPO
     ↓             ↓           ↓              ↓                            ↓
Meta-Intent   Intentional   Sophisticated   Conceptual                Phylogenetic
Definition    Learning      Intentions      Modules                   Optimization
```

MetaLIMEN est le **premier module** qui s'exécute, définissant les intentions qui guideront tout le système.

## Architecture fonctionnelle

### Composants principaux

| Composant | Fonction | Code |
|-----------|----------|------|
| **Simple Embedder** | Vecteur d'un texte : moyenne de ses mots (Word2Vec, GloVe) | `SimpleWordEmbedder` |
| **DeepSeek Embedder** | Variante avec un modèle de langue local (Qwen2.5-Math-7B) | `DeepSeekEmbedder` |
| **Word2Vec** | Apprend les vecteurs de mots sur le corpus conceptuel, sur CPU | `word2vec.py` |
| **Meta-Intention Space** | Position unitaire de chaque intention, en 64 dimensions | `MetaIntentionSpace` |
| **MetaLimenCore** | Petit réseau qui rassemble chaque domaine et écarte les autres | `core.py`, `training.py` |
| **Curriculum Generator** | Critères de filtrage et étapes pour le SFT guidé | `SimpleCurriculumGenerator` |
| **Mesures** | Distances, cohérence, domaine le plus proche | `metrics.py` |

Tout se trouve dans `modules/meta_limen/`.

### D'un texte à une position

1. `tokenize` garde les mots porteurs de sens (« the », « of »… sont écartés).
2. L'embedder fait la moyenne des vecteurs de ces mots, `DomainIntentionMapper` la ramène à une longueur de 1.
3. `MetaIntentionSpace` donne la position dans l'espace méta-intentionnel.

L'espace a deux états :

- **entraîné** : `meta_space_checkpoint` désigne un fichier écrit par `scripts/train_meta_limen.py` ;
- **non entraîné** : une projection aléatoire fixe (`initialization: random_normal`). Elle conserve à peu près les ressemblances de départ et ne sépare rien.

Si la description d'un domaine ne contient aucun mot connu, MetaLIMEN s'arrête avec une erreur au lieu de renvoyer un vecteur nul.

## Configuration

| Fichier | Domaines | Embedder | Demande |
|---|---|---|---|
| `configs/meta_limen_4_domains.yaml` | physics, biology, economics, psychology | Word2Vec appris sur le corpus | un CPU |
| `configs/meta_limen_config.yaml` | les six domaines spécialisés | Qwen2.5-Math-7B | le modèle téléchargé par `scripts/download_base_model.py` |

Chaque domaine a un nom, une description, une priorité et un poids. `learning_objectives`, `curriculum_priorities` et `keywords` sont facultatifs : sans eux, MetaLIMEN prend les mots de la description et le poids du domaine.

`pretrained_embeddings` accepte aussi un fichier Word2Vec ou GloVe au format texte.

## Pipeline d'entraînement

### 1. Corpus conceptuel

`data/conceptual_corpus/` contient un fichier par domaine et une phrase par ligne : 40 phrases en anglais pour chacun des quatre domaines. Elles ont été écrites pour ce Sprint 1 ; elles ne viennent d'aucun jeu de données publié.

### 2. Entraînement
```bash
python scripts/train_meta_limen.py \
  --config configs/meta_limen_4_domains.yaml \
  --conceptual_data data/conceptual_corpus \
  --output models/meta_limen
```
Quelques secondes sur CPU. Le dossier reçoit `word_vectors.txt`, `meta_limen_core.pt` et `training_history.json`.

### 3. Intentions
```bash
python scripts/prepare_conceptual_data.py \
  --config configs/meta_limen_4_domains.yaml \
  --output_dir data/processed/intentions
```
`concepts.jsonl` contient une intention par ligne. Depuis Python :

```python
from modules.meta_limen.meta_limen import MetaLIMEN

limen = MetaLIMEN("configs/meta_limen_4_domains.yaml")
intentions = limen.define_learning_intentions()
curriculum = limen.generate_sft_curriculum(intentions)
```

### 4. Mesure des critères
```bash
python scripts/evaluate_meta_limen.py --output models/meta_limen/criteria.json
```

## Mesures du Sprint 1

### Protocole

Pour chacune des cinq graines (42 à 46), 20 % des phrases de chaque domaine sont mises de côté. Les vecteurs de mots et l'espace sont appris sur le reste. On mesure ensuite :

- les **intentions** : une position par domaine, calculée sur sa description, qui ne fait pas partie du corpus ;
- les **phrases mises de côté** : 32 par graine.

Les mêmes mesures avant l'espace (« mots seuls ») montrent ce qu'il apporte.

### Résultats

Critère de la roadmap : distance cosinus > 0,7 entre domaines différents.

| Graine | Paire la plus proche | Distance | Mots seuls |
|---|---|---|---|
| 42 | economics / psychology | 0,981 | 0,313 |
| 43 | economics / psychology | **0,488** | 0,278 |
| 44 | physics / biology | 0,759 | 0,273 |
| 45 | economics / psychology | 0,881 | 0,276 |
| 46 | physics / biology | 0,952 | 0,305 |

**Le critère est atteint sur 4 graines sur 5, donc pas de façon fiable.** L'espace entraîné sur tout le corpus par la commande de l'étape 2 l'atteint : sa paire la plus proche, physics / biology, est à 0,743.

| Phrases jamais vues, moyenne [pire graine] | Espace | Mots seuls |
|---|---|---|
| Distance minimale entre centres de domaines | 0,479 [0,271] | 0,115 [0,061] |
| Paires de phrases à plus de 0,7 | 77 % [72 %] | 20 % [10 %] |
| Cohérence dans un domaine (similarité) | 0,492 [0,419] | 0,455 [0,382] |
| Phrases les plus proches de leur domaine | 74 % [63 %] | 64 % [56 %] |

L'espace écarte nettement les domaines, mais généralise moyennement : sur des phrases nouvelles, les centres de domaines restent sous 0,7 et une phrase sur quatre se place plus près d'un autre domaine. Le corpus est petit : 59 à 64 % des mots des phrases mises de côté n'apparaissent pas dans les 128 phrases d'apprentissage, et 1 à 5 phrases sur 32 n'ont aucun mot connu.

Ces nombres sont identiques d'un lancement à l'autre, quel que soit le nombre de threads. Un autre processeur ou une autre version de PyTorch peut les décaler légèrement.

### Limites connues

- La régularisation (`regularization_weight`) n'a aucun effet : elle porte sur des vecteurs déjà ramenés à une longueur de 1 et vaut toujours 1.
- `configs/meta_limen_config.yaml` annonce d'autres cibles (`intention_coherence: 0.8`, `domain_separation: 0.3`). Seul le critère de la roadmap est vérifié ici.
- `output/meta_limen_core/meta_limen_core.pt` a été entraîné sur des vecteurs Qwen non normalisés. MetaLIMEN normalise ses vecteurs : il faut le réentraîner avant de l'indiquer dans `meta_space_checkpoint`.

## Intégration avec SFT

`provide_sft_guidance` et `scripts/train_intentional_sft.py` utilisent les intentions, mais le filtrage des données est encore grossier et relève du Sprint 2 :

- `provide_sft_guidance` renvoie toutes les données pour chaque domaine ;
- avec la configuration par défaut, les mots-clés comprennent « of », « and » ou « on » : chaque domaine retient 120 à 142 des 142 exemples de `data/prompts.jsonl`, et un même exemple est gardé une fois par domaine.

## Limitations et scope

### Ce que MetaLIMEN fait
✅ **Définit intentions simples** sans base linguistique complexe  
✅ **Guide SFT** selon objectifs conceptuels de haut niveau  
✅ **Résout bootstrap** : intentions avant capacités linguistiques  
✅ **Curriculum simple** basé sur priorités de domaines  

### Ce que MetaLIMEN ne fait pas
❌ **Compréhension linguistique complexe** (rôle de SFT + FullLIMEN)  
❌ **Validation temps réel** (rôle de FullLIMEN)  
❌ **Apprentissage adaptatif** (trop complexe pour ce stade)  
❌ **Interaction avec modules avancés** (rôle de FullLIMEN)  

## Roadmap

- [x] **v1.0** : Définition intentions simples par domaine
- [x] **v1.1** : Génération curriculum SFT basique
- [x] **v2.0** : Embeddings simples appris sur le corpus conceptuel (Word2Vec)
- [ ] **v2.1** : Affinement filtrage données
- [ ] **v2.2** : Distance > 0,7 sur toutes les graines (corpus plus large ou vecteurs GloVe préentraînés)
- [ ] **v3.0** : Adaptation légère basée sur feedback SFT
- [ ] **v3.1** : Extension à nouveaux domaines

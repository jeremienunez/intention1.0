# Documentation Curiosity-Driven AI

## Vue d'ensemble

Cette documentation couvre tous les modules et composants du système Curiosity-Driven AI, une intelligence artificielle guidée par la curiosité intrinsèque avec un superviseur intentionnel (LIMEN).

> **À lire d'abord** : seuls MetaLIMEN, les scripts SFT et un contrôleur à règles simples sont codés. Les autres modules sont des documents de conception, et leurs chiffres sont des objectifs, pas des mesures. L'[état actuel](../readme.md#état-actuel) est tenu à jour dans le README.

## 📚 Table des matières

### 🏗️ Architecture générale
- [**README principal**](../readme.md) - Vue d'ensemble complète du projet
- [**Roadmap détaillée**](../ROADMAP.md) - Planification sprint par sprint (sprint 1 en cours)
- [**Logique du pipeline**](../readme.md#logique-et-dépendances-du-pipeline) - Ordre critique des modules
- [**🚀 Architecture Group Think Phylogénétique**](architecture/group_think_integration.md) - **RÉVOLUTION ARCHITECTURALE**

### 🧠 Modules principaux

#### 00. [MetaLIMEN (Meta-Latent Intent Meta-Emergent Nexus)](modules/00_meta_limen.md)
**Point de départ intentionnel** - Définition intentions pré-linguistiques
- Résolution du paradoxe bootstrap
- Embeddings simples pour intentions de haut niveau
- Génération curriculum SFT guidé par intentions
- Premier module du pipeline révolutionnaire

#### 01. [SFT (Supervised Fine-Tuning)](modules/01_sft.md)
**Base linguistique intentionnelle** - Fine-tuning guidé par MetaLIMEN
- Configuration optimisée RTX 3090 (24GB VRAM)
- Pipeline GSM8K, MATH orienté par intentions
- Apprentissage linguistique dirigé conceptuellement

#### 02. [FullLIMEN (Latent Intent Meta-Emergent Nexus)](modules/02_limen.md)
**Intentions sophistiquées** - Raffinement post-SFT avec capacités linguistiques
- Espace phylogénétique conceptuel inspiré Nature Communications
- ML-guided SPR conceptuel avec 19 features
- Validation post-génération et guidance modules avancés
- Bootstrap confidence et Robinson-Foulds conceptuel

#### 03. [Modules de Curiosité (ICM & RND)](modules/03_curiosity_modules.md)
**Exploration conceptuelle phylogénétique** - Curiosité dans l'espace conceptuel
- ICM conceptuel : Forward/inverse models pour concepts
- RND conceptuel : Nouveauté dans l'espace phylogénétique
- IMGEP : Génération autonome de buts conceptuels sous guidance FullLIMEN

#### 04. [Transformer² (CascadeTransformer)](modules/04_transformer_squared.md)
**Raffinement intentionnel** - Architecture cascade guidée phylogénétiquement
- Coarse model (figé) → Refiner model guidé par intentions
- Correction automatique orientée conceptuellement
- Validation FullLIMEN à chaque étape du raffinement

#### 05. [diffu-GRPO](modules/05_diffu_grpo.md)
**Optimisation phylogénétique globale** - RL dans l'espace conceptuel
- Policy gradient sur concepts phylogénétiques
- Reward shaping multi-objectifs (vraisemblance, intention, curiosité)
- PPO avec intégration FullLIMEN pour cohérence intentionnelle

### 🔧 Modules en développement

Les modules suivants sont prévus dans la roadmap, sans code pour l'instant :

#### 06. Planning Conceptuel (MCTS + Tree-of-Thoughts)
**Planification phylogénétique** - Exploration d'arbres conceptuels
- Monte Carlo Tree Search dans l'espace phylogénétique conceptuel
- Tree-of-Thoughts pour génération de chaînes conceptuelles
- Validation FullLIMEN des intentions de planification conceptuelle

#### 07. Phylogenetic Mythèmes (XNets)
**Homologies conceptuelles** - Détection d'isomorphismes phylogénétiques
- SPR-guided search pour homologies inter-domaines
- Bootstrap validation des mythèmes découverts
- Transfer learning basé sur similarités phylogénétiques conceptuelles

#### 08. Spaced Repetition & Continual Learning
**Mémoire conceptuelle** - Apprentissage continu intentionnel
- SM-2 adapté aux concepts phylogénétiques
- EWC pour préservation intentions acquises
- LoRA adapters pour nouvelles branches conceptuelles

#### 09. Ingestion Web Conceptuelle
**Apprentissage dynamique intentionnel** - Mise à jour guidée par intentions
- Selenium pour scraping orienté par intentions FullLIMEN
- Filtrage phylogénétique du contenu problématique
- Intégration avec continual learning conceptuel

#### 10. API Conceptuelle Temps Réel
**Interface phylogénétique** - Communication conceptuelle temps réel
- FastAPI avec endpoints phylogénétiques conceptuels
- Dashboard monitoring intentions et arbres conceptuels
- Métriques FullLIMEN et performance système phylogénétique

### 🚀 Architecture Révolutionnaire

#### [Group Think Phylogénétique](architecture/group_think_integration.md)
**Architecture révolutionnaire** - Agents concurrents collaborant au niveau token
- Transformation modules → agents collaboratifs phylogénétiques
- Shared visibility phylogénétique et coordination token-level  
- Objectifs : latence réduite 50%+, qualité émergente +30%
- Base scientifique : [ArXiv Group Think](https://arxiv.org/abs/2505.11107) + phylogénie conceptuelle
- Résolution complète des gaps logiques architecturaux

**Objectifs visés** (pas encore codé, rien n'est mesuré) :
- **Latence** : ~1-2s vs ~5-10s (pipeline séquentiel)
- **GPU utilization** : >90% avec edge inference
- **Qualité émergente** : +30% vs agent unique
- **Architecture agent** : Formalisée selon standards industriels

---

## 🎯 Pipeline révolutionnaire MetaLIMEN → FullLIMEN

⚠️ **RÉVOLUTION ARCHITECTURALE** : L'ordre d'entraînement transforme l'apprentissage en construction phylogénétique intentionnelle :

```
MetaLIMEN → SFT_Guided → FullLIMEN → Conceptual_Modules → Conceptual_GRPO
     ↓           ↓           ↓              ↓                     ↓
Meta-Intent  Intentional  Sophisticated  Phylogenetic        Optimization
Definition   Learning     Intentions     Exploration         Integration
```

**Pourquoi cette révolution ?**
- **MetaLIMEN résout le bootstrap** : Intentions simples → Capacités complexes
- **SFT devient intentionnel** : Apprentissage guidé par objectifs conceptuels
- **FullLIMEN raffine sophistication** : Intentions complexes avec capacités linguistiques
- **Modules phylogénétiques** : Tous travaillent dans l'espace conceptuel phylogénétique
- **GRPO conceptuel optimise** : Système intégré dans l'espace des concepts

---

## 📊 Métriques visées

### Métriques intentionnelles
- **Intention Coherence** : Cohérence MetaLIMEN → FullLIMEN >0.8
- **Bootstrap Success** : Résolution paradoxe bootstrap
- **Phylogenetic Likelihood** : Vraisemblance conceptuelle >0.7
- **Conceptual Transfer** : Performance cross-domain +25%

### Métriques phylogénétiques
- **Bootstrap Confidence** : Validation statistique >70%
- **Robinson-Foulds Distance** : Stabilité arbres conceptuels
- **SPR Prediction Accuracy** : ML-guided search >80%
- **Mythème Discovery** : Homologies conceptuelles validées

---

## 🛠️ Configuration & Déploiement

### Configurations GPU optimisées

#### RTX 3090 (24GB VRAM)
```yaml
batch_size: 8
gradient_accumulation_steps: 2
fp16: true
peft_enable: false  # Full fine-tuning possible avec 24GB
hidden_dim: 768     # Dimension complète
num_layers: 6       # Plus de couches possibles
```

#### Configuration système
- **CPU** : AMD Ryzen 9 7900 (12-core/24-thread)
- **RAM** : 64GB DDR4/DDR5
- **GPU** : RTX 3090 24GB VRAM
- **Stockage** : SSD NVMe 1TB+ recommandé

### Variables d'environnement
```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0  # RTX 3090
export LIMEN_MODEL=models/limen/latest.pt
```

---

## 🧪 Tests & Qualité

### Suite de tests
```bash
# Tout, comme la CI
pytest --cov=modules --cov=orchestration --cov-fail-under=90

# Tests unitaires : MetaLIMEN, contrôleur
pytest tests/unit

# Tests d'intégration : chaque script lancé en ligne de commande, sur CPU
pytest tests/integration
```

### Couverture cible
- **Tests unitaires** : 90 % au minimum, exigés par la CI (97 % mesurés)
- **Tests d'intégration** : Tous les workflows critiques
- **Tests de performance** : à écrire

---

## 🚀 Getting Started

### Installation rapide
```bash
git clone https://github.com/jeremienunez/intention1.0.git
cd intention1.0
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Premier entraînement
```bash
# 1. MetaLIMEN : vecteurs de mots et espace méta-intentionnel, sur CPU
python scripts/train_meta_limen.py \
  --config configs/meta_limen_4_domains.yaml \
  --conceptual_data data/conceptual_corpus \
  --output models/meta_limen

# 2. Mesurer les critères du Sprint 1
python scripts/evaluate_meta_limen.py

# 3. SFT guidé (modèle de base téléchargé, GPU conseillé)
python scripts/download_base_model.py
python scripts/train_intentional_sft.py \
  --config configs/meta_limen_4_domains.yaml \
  --prompts data/prompts.jsonl \
  --model_name_or_path models/base/qwen2.5-math-7b \
  --peft --lora_target_modules q_proj,v_proj \
  --output_dir models/sft_finetuned
```

Les mots-clés des quatre domaines ne retiennent que 6 des 142 exemples de `data/prompts.jsonl` : assez pour vérifier que tout s'enchaîne, trop peu pour un vrai entraînement. Des données par domaine sont prévues au Sprint 2.

---

## 📖 Ressources additionnelles

### Références scientifiques
- **ICM** : Pathak et al. (2017) - Curiosity-driven Exploration
- **RND** : Burda et al. (2018) - Random Network Distillation
- **MCTS** : Silver et al. (2016) - AlphaGo Zero
- **Transformers** : Vaswani et al. (2017) - Attention Is All You Need

### Community & Support
- **GitHub Issues** : Bug reports et feature requests
- **Discord** : Discussion temps réel (lien dans README principal)
- **Documentation** : Ce répertoire docs/ (mise à jour continue)

---

*Cette documentation évolue avec le projet. Chaque module est documenté en détail dans son fichier dédié.* 
# World Cup Simulation Studio

Plateforme interactive de simulation de la Coupe du Monde 2026 (48 equipes, format FIFA).

## Stack
- Python 3.10+
- Streamlit (UI)
- Plotly (charts interactifs)
- Pandas / NumPy / SciPy (data + optimisation)
- Pillow (assets Instagram 1080x1350)

## Installation
```bash
pip install -r requirements.txt
```

## Lancement
```bash
cd world_cup_project
streamlit run ui/app.py
```

## Structure
```
world_cup_project/
  data/matches_weighted.csv     # dataset d'entree (historique 2002-2026)
  flags/                        # drapeaux PNG + teams_mapping.csv
  simulation/
    trainer.py                  # fit attack/defense (Poisson log-lik)
    match_engine.py             # simulation 1 match
    tournament_engine.py        # groupes + R32 -> Finale
    simulator.py                # Monte Carlo
  analysis/
    stories.py                  # upsets / Tunisie / crazy matches
    visualizations.py           # Plotly + Instagram PNG
  ui/app.py                     # interface Streamlit 6 pages
  assets/charts/                # images Instagram 1080x1350
  outputs/                      # CSV, JSON, simulations
  config.yaml                   # parametres modifiables
```

## Pipeline
1. `trainer.py` apprend attack/defense par equipe (toutes equipes du dataset).
2. `tournament_engine.py` charge le draw 2026 (48 equipes, 12 groupes).
3. `simulator.py` lance N simulations Monte Carlo.
4. `analysis/stories.py` extrait upsets, parcours Tunisie, matchs fous.
5. `analysis/visualizations.py` genere charts Plotly + images Instagram.
6. `ui/app.py` orchestre et affiche tout.

## Configuration
Tous les parametres sont dans `config.yaml` et modifiables depuis la sidebar Streamlit.

"""
diagnose_most_probable.py - Verifie le bug 'France absente du most probable'.
"""
import sys
sys.path.insert(0, '.')
import yaml
import numpy as np
import pandas as pd
import json

from simulation.trainer import fit_strengths
from simulation.match_engine import get_strengths
from simulation.biases import apply_biases
from simulation.simulator import run_monte_carlo, build_scenarios

cfg = yaml.safe_load(open('config.yaml'))
df = pd.read_csv('data/matches_weighted.csv')
s = fit_strengths(df, decay_attack=cfg['ATTACK_DECAY'], decay_defense=cfg['DEFENSE_DECAY'],
                  league_avg_goals=cfg['LEAGUE_AVG_GOALS'])
s2, _ = apply_biases(s, cfg)
strengths = get_strengths(s2)

# Lancer 2000 sims
res = run_monte_carlo(strengths, cfg['LEAGUE_AVG_GOALS'],
                      n_sims=2000, seed=42, track_team='France',
                      batch_size=5000, keep_sample=True, keep_brackets=200)

# AGGREGAT : argmax de la qualif par groupe
print("=" * 70)
print("ARGMAX DES QUALIFICATION PROBS PAR GROUPE (le VRAI most probable)")
print("=" * 70)
from data.qualified_teams_2026 import WC_2026_GROUPS

# Pour chaque groupe, on prend l'argmax des qualification_probs parmi les 4 equipes
for letter, teams in WC_2026_GROUPS.items():
    probs = [(t, res['qualification_probs'].get(t, 0)) for t in teams]
    probs.sort(key=lambda x: -x[1])
    top1, top2 = probs[0], probs[1]
    fr_in = "France" in teams
    print(f"  Groupe {letter} : 1er={top1[0]:20s} ({100*top1[1]:.1f}%) 2e={top2[0]:20s} ({100*top2[1]:.1f}%)"
          + (" <-- GROUPE FRANCE" if fr_in else ""))

# SAMPLE SIM (utilisee actuellement par _build_most_probable_scenario)
print("\n" + "=" * 70)
print("SAMPLE SIM (la mediane - ce que most probable utilise MAINTENANT)")
print("=" * 70)
for letter in ['I']:  # Focus sur le groupe de la France
    info = res['sample_sim']['group_results'][letter]
    print(f"\nGroupe {letter} dans la sample sim :")
    for i, (team, stats) in enumerate(info['standings']):
        print(f"  {i+1}. {team:20s} pts={stats['pts']} GD={stats['gf']-stats['ga']:+d} GF={stats['gf']}")

# Most probable scenario
print("\n" + "=" * 70)
print("MOST PROBABLE SCENARIO - BRACKET R32")
print("=" * 70)
most, _ = build_scenarios(res, res['sample_sim']['group_results'])
print(f"Champion: {most['champion']}")
print(f"\nMatchs R32 dans le most probable :")
for i, m in enumerate(most['bracket']['R32']):
    p_a = 100 * m['p_a']
    p_b = 100 * m['p_b']
    print(f"  R32 #{i+1:2d} : {m['team_a']:20s} vs {m['team_b']:20s} | score {m['score_a']}-{m['score_b']} | p_a={p_a:.1f}% p_b={p_b:.1f}%")

# Verifier si France apparait
all_teams_in_bracket = set()
for stage in most['bracket']:
    for m in most['bracket'][stage]:
        all_teams_in_bracket.add(m['team_a'])
        all_teams_in_bracket.add(m['team_b'])
print(f"\nFrance apparait dans le most probable: {'France' in all_teams_in_bracket}")
print(f"Nombre d'equipes uniques dans le bracket: {len(all_teams_in_bracket)}")

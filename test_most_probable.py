"""
test_most_probable.py - Verifie que les scores du "Most Probable" sont varies.
"""
import sys, os
sys.path.insert(0, '.')
import yaml
import pandas as pd
from collections import Counter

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

# 1000 sims
res = run_monte_carlo(strengths, cfg['LEAGUE_AVG_GOALS'],
                      n_sims=1000, seed=42, track_team='Tunisia',
                      batch_size=5000, keep_sample=True, keep_brackets=200)

most, chaos = build_scenarios(res, res['sample_sim']['group_results'])
print(f"Most probable champion: {most['champion']}")

# Compter tous les scores dans le bracket
score_counter = Counter()
for stage, matches in most['bracket'].items():
    for m in matches:
        score_counter[f"{m['score_a']}-{m['score_b']}"] += 1

print(f"\nDistribution des scores dans le Most Probable scenario:")
for score, count in sorted(score_counter.items(), key=lambda x: -x[1]):
    print(f"  {score}: {count} matchs")

unique_scores = len(score_counter)
print(f"\nNombre de scores uniques: {unique_scores}")
print(f"Nombre total de matchs: {sum(score_counter.values())}")

# Verdict
if unique_scores >= 3:
    print(f"OK: scores varies ({unique_scores} differents)")
else:
    print(f"PROBLEME: scores trop homogenes ({unique_scores} differents)")

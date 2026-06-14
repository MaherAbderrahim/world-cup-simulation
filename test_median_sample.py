"""
test_median_sample.py - Verifie que sample_sim est la sim mediane, pas la 1ere.
"""
import sys, os
sys.path.insert(0, '.')
import yaml
import numpy as np
import pandas as pd

from simulation.trainer import fit_strengths
from simulation.match_engine import get_strengths
from simulation.biases import apply_biases
from simulation.simulator import run_monte_carlo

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

# Verifier qu'on a bien des brackets stockes
print(f"all_brackets count: {len(res.get('all_brackets', []))}")
print(f"sample_sim is not None: {res.get('sample_sim') is not None}")

if res.get('sample_sim'):
    sample = res['sample_sim']
    # Compter le total de buts de la sample
    sample_goals = sum(m['score_a'] + m['score_b']
                       for ms in sample['group_results'].values() for m in ms['matches']) \
                 + sum(m['score_a'] + m['score_b']
                       for ms in sample['bracket'].values() for m in ms)
    print(f"Sample sim total goals: {sample_goals}")

    # Comparer avec la distribution des 200 brackets stockes
    all_goals = []
    for s in res.get('all_brackets', []):
        g = sum(m['score_a'] + m['score_b']
                for ms in s['group_results'].values() for m in ms['matches']) \
          + sum(m['score_a'] + m['score_b']
                for ms in s['bracket'].values() for m in ms)
        all_goals.append(g)
    all_goals_arr = np.array(all_goals)
    print(f"Distribution goals: min={all_goals_arr.min()}, median={np.median(all_goals_arr):.0f}, mean={all_goals_arr.mean():.1f}, max={all_goals_arr.max()}")
    print(f"Sample position vs median: diff={sample_goals - np.median(all_goals_arr):+.0f}")

    # La sample devrait etre la mediane (donc proche de la mediane)
    diff_to_median = abs(sample_goals - np.median(all_goals_arr))
    print(f"\n=== VERDICT ===")
    if diff_to_median <= 1:  # tolerance de 1 but
        print(f"OK: sample_sim est la sim mediane (diff={diff_to_median:.0f} but)")
    else:
        print(f"PROBLEME: sample_sim n'est PAS la mediane (diff={diff_to_median:.0f} but)")

    # Aussi tester que la sample est differente de la premiere sim
    first_goals = all_goals[0]
    print(f"\nFirst sim goals: {first_goals}")
    print(f"Sample sim goals: {sample_goals}")
    if first_goals != sample_goals:
        print("OK: sample_sim != first sim")
    else:
        print("ATTENTION: sample_sim == first sim (peut etre un hasard)")

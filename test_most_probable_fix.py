"""
test_most_probable_fix.py - Verifie que la France apparait dans le most probable.
"""
import sys
sys.path.insert(0, '.')
import yaml
import pandas as pd

from simulation.trainer import fit_strengths
from simulation.match_engine import get_strengths
from simulation.biases import apply_biases
from simulation.simulator import run_monte_carlo
from simulation.most_probable import build_most_probable

cfg = yaml.safe_load(open('config.yaml'))
df = pd.read_csv('data/matches_weighted.csv')
s = fit_strengths(df, decay_attack=cfg['ATTACK_DECAY'], decay_defense=cfg['DEFENSE_DECAY'],
                  league_avg_goals=cfg['LEAGUE_AVG_GOALS'])
s2, _ = apply_biases(s, cfg)
strengths = get_strengths(s2)

# Test avec 3 seeds differents
for seed in [42, 7, 123, 999, 2024]:
    res = run_monte_carlo(strengths, cfg['LEAGUE_AVG_GOALS'],
                          n_sims=2000, seed=seed, track_team='France',
                          batch_size=5000, keep_sample=True, keep_brackets=200)
    most = build_most_probable(res, strengths)

    # France dans le bracket ?
    teams_in_bracket = set()
    for stage in most['bracket']:
        for m in most['bracket'][stage]:
            teams_in_bracket.add(m['team_a'])
            teams_in_bracket.add(m['team_b'])

    france_in = "France" in teams_in_bracket
    print(f"Seed {seed:4d} : champion={most['champion']:20s} | France in bracket: {france_in}")

    # Afficher le groupe I
    gr_i = most['group_results']['I']
    print(f"  Groupe I (most probable) :")
    for i, (team, stats) in enumerate(gr_i['standings']):
        print(f"    {i+1}. {team:20s} pts={stats['pts']} GD={stats['gf']-stats['ga']:+d} W={stats['w']}D={stats['d']}L={stats['l']}")
    print()

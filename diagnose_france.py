"""
diagnose_france.py - Identifie la cause racine du probleme France.
"""
import sys
sys.path.insert(0, '.')
import yaml
import numpy as np
import pandas as pd

from simulation.trainer import fit_strengths
from simulation.match_engine import get_strengths, expected_goals_pair, match_probabilities
from simulation.biases import apply_biases
from simulation.simulator import run_monte_carlo
from data.qualified_teams_2026 import WC_2026_GROUPS

cfg = yaml.safe_load(open('config.yaml'))
df = pd.read_csv('data/matches_weighted.csv')

# Etape 1 : forces brutes (avant biais)
print("=" * 70)
print("ETAPE 1 : FORCES BRUTES (avant biais)")
print("=" * 70)
s = fit_strengths(df, decay_attack=cfg['ATTACK_DECAY'], decay_defense=cfg['DEFENSE_DECAY'],
                  league_avg_goals=cfg['LEAGUE_AVG_GOALS'])

# Groupes concernes
group_F_teams = WC_2026_GROUPS['F']  # Netherlands, Japan, Sweden, Tunisia
group_I_teams = WC_2026_GROUPS['I']  # France, Senegal, Iraq, Norway

print("\nGroupe F (Netherlands, Japan, Sweden, Tunisia):")
for t in group_F_teams:
    row = s[s['team'] == t]
    if len(row) > 0:
        r = row.iloc[0]
        print(f"  {t:25s} att={r['attack']:.3f} def={r['defense']:.3f} strength={r['strength']:.2f} n={int(r['n_matches'])}")

print("\nGroupe I (France, Senegal, Iraq, Norway):")
for t in group_I_teams:
    row = s[s['team'] == t]
    if len(row) > 0:
        r = row.iloc[0]
        print(f"  {t:25s} att={r['attack']:.3f} def={r['defense']:.3f} strength={r['strength']:.2f} n={int(r['n_matches'])}")

# Etape 2 : forces apres biais
print("\n" + "=" * 70)
print("ETAPE 2 : FORCES AVEC BIAIS")
print("=" * 70)
s2, bias_map = apply_biases(s, cfg)
print(f"Biais configures: {bias_map}")
print("\nGroupe I avec biais:")
for t in group_I_teams:
    row = s2[s2['team'] == t]
    if len(row) > 0:
        r = row.iloc[0]
        print(f"  {t:25s} att={r['attack']:.3f} def={r['defense']:.3f} strength={r['strength']:.2f} bias={r['bias']:.2f}")

# Etape 3 : calcul des probas de chaque match
print("\n" + "=" * 70)
print("ETAPE 3 : PROBABILITES DE CHAQUE MATCH DU GROUPE I")
print("=" * 70)
strks = get_strengths(s2)
league_avg = cfg['LEAGUE_AVG_GOALS']

for a in group_I_teams:
    for b in group_I_teams:
        if a >= b:
            continue
        sa = strks.get(a, {"attack": 1.0, "defense": 1.0})
        sb = strks.get(b, {"attack": 1.0, "defense": 1.0})
        lam_a, lam_b = expected_goals_pair(sa['attack'], sb['defense'],
                                             sb['attack'], sa['defense'], league_avg)
        p_h, p_d, p_a = match_probabilities(lam_a, lam_b, max_goals=12)
        print(f"  {a:15s} vs {b:15s} : lam_a={lam_a:.2f} lam_b={lam_b:.2f} | P({a})={100*p_h:.1f}% P(draw)={100*p_d:.1f}% P({b})={100*p_a:.1f}%")

# Etape 4 : Monte Carlo pour mesurer la qualif de France
print("\n" + "=" * 70)
print("ETAPE 4 : MONTE CARLO 2000 SIMS - QUALIF FRANCE")
print("=" * 70)
res = run_monte_carlo(strks, league_avg, n_sims=2000, seed=42,
                      track_team='France', batch_size=5000, keep_sample=True, keep_brackets=50)
tun = res['tunisia_summary']
fr = res['tunisia_summary']  # C'est juste le summary de l'equipe trackee
qualif = res['qualification_probs'].get('France', 0) * 100
r32 = res['stage_reach_probs'].get('R32', {}).get('France', 0) * 100
print(f"\nFrance qualif% : {qualif:.2f}%")
print(f"France R32%    : {r32:.2f}%")

# Top 10 des equipes qui se qualifient le plus
print("\nTop 10 qualif% :")
sorted_q = sorted(res['qualification_probs'].items(), key=lambda x: -x[1])[:10]
for t, p in sorted_q:
    print(f"  {t:25s} {100*p:.1f}%")

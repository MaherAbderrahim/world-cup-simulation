"""
test_bias_fix.py - Verifie que le fix F1 fonctionne.
Compare Tunisie qualif% avec/sans focus team mode.
"""
import sys, os
sys.path.insert(0, '.')
import yaml
import copy
import pandas as pd
import numpy as np

from simulation.trainer import fit_strengths
from simulation.match_engine import get_strengths
from simulation.biases import apply_biases
from simulation.simulator import run_monte_carlo

cfg = yaml.safe_load(open('config.yaml'))
df = pd.read_csv('data/matches_weighted.csv')
s = fit_strengths(df,
    decay_attack=cfg['ATTACK_DECAY'],
    decay_defense=cfg['DEFENSE_DECAY'],
    league_avg_goals=cfg['LEAGUE_AVG_GOALS'])

# ---- Test 1 : SANS focus team (baseline attendue) ----
s2, _ = apply_biases(s, cfg)
strengths = get_strengths(s2)
res_baseline = run_monte_carlo(
    strengths, cfg['LEAGUE_AVG_GOALS'],
    n_sims=1000, seed=42, track_team='Tunisia',
    batch_size=5000, keep_sample=False,
)
tun_b = res_baseline['tunisia_summary']
print(f"BASELINE (no focus)  : Tunisie qualif={tun_b['pct_qualification']:.2f}% R32={tun_b['pct_R32']:.2f}%")

# ---- Test 2 : focus team Tunisie +20% ----
cfg2 = copy.deepcopy(cfg)
cfg2['FOCUS_TEAM_MODE'] = {'enabled': True, 'team': 'Tunisia', 'bias_override': 1.20}
s3, bias_map2 = apply_biases(s, cfg2)
print(f"Focus bias map: {bias_map2.get('Tunisia', 1.0)}")
strengths2 = get_strengths(s3)
# Verifier que les valeurs ont change
tun_row = s3[s3['team'] == 'Tunisia'].iloc[0]
print(f"Tunisie biased: attack={tun_row['attack']:.3f} defense={tun_row['defense']:.3f} strength={tun_row['strength']:.3f}")
res_boost = run_monte_carlo(
    strengths2, cfg['LEAGUE_AVG_GOALS'],
    n_sims=1000, seed=42, track_team='Tunisia',
    batch_size=5000, keep_sample=False,
)
tun_x = res_boost['tunisia_summary']
print(f"BOOST (Tunisia +20%): Tunisie qualif={tun_x['pct_qualification']:.2f}% R32={tun_x['pct_R32']:.2f}%")
print(f"Delta qualif: {tun_x['pct_qualification'] - tun_b['pct_qualification']:+.2f} pts")
print(f"Delta R32   : {tun_x['pct_R32'] - tun_b['pct_R32']:+.2f} pts")

# ---- Test 3 : focus team Tunisie -20% ----
cfg3 = copy.deepcopy(cfg)
cfg3['FOCUS_TEAM_MODE'] = {'enabled': True, 'team': 'Tunisia', 'bias_override': 0.80}
s4, _ = apply_biases(s, cfg3)
strengths3 = get_strengths(s4)
tun_row4 = s4[s4['team'] == 'Tunisia'].iloc[0]
print(f"\nTunisie -20%: attack={tun_row4['attack']:.3f} defense={tun_row4['defense']:.3f} strength={tun_row4['strength']:.3f}")
res_deboost = run_monte_carlo(
    strengths3, cfg['LEAGUE_AVG_GOALS'],
    n_sims=1000, seed=42, track_team='Tunisia',
    batch_size=5000, keep_sample=False,
)
tun_d = res_deboost['tunisia_summary']
print(f"NERF (Tunisia -20%)  : Tunisie qualif={tun_d['pct_qualification']:.2f}% R32={tun_d['pct_R32']:.2f}%")
print(f"Delta qualif: {tun_d['pct_qualification'] - tun_b['pct_qualification']:+.2f} pts")
print(f"Delta R32   : {tun_d['pct_R32'] - tun_b['pct_R32']:+.2f} pts")

print("\n=== VERDICT ===")
delta_boost = tun_x['pct_qualification'] - tun_b['pct_qualification']
delta_nerf = tun_d['pct_qualification'] - tun_b['pct_qualification']
if delta_boost > 3 and delta_nerf < -3:
    print(f"OK: le bias fonctionne. Boost={delta_boost:+.1f}pts, Nerf={delta_nerf:+.1f}pts")
else:
    print(f"PROBLEME: deltas trop faibles. Boost={delta_boost:+.1f}pts, Nerf={delta_nerf:+.1f}pts")
    print("Le bug de biais n'est pas completement corrige.")

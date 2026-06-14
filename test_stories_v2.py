"""
test_stories_v2.py - Verifie que stories_v2 genere des recits exploitables.
"""
import sys, os
sys.path.insert(0, '.')
import yaml
import pandas as pd
import json

from simulation.trainer import fit_strengths
from simulation.match_engine import get_strengths
from simulation.biases import apply_biases
from simulation.simulator import run_monte_carlo
from analysis.stories_v2 import (
    crazy_match_stories, signature_upsets, tunisia_paths,
    tunisia_highlights, save_rich_stories
)

cfg = yaml.safe_load(open('config.yaml'))
df = pd.read_csv('data/matches_weighted.csv')
s = fit_strengths(df, decay_attack=cfg['ATTACK_DECAY'], decay_defense=cfg['DEFENSE_DECAY'],
                  league_avg_goals=cfg['LEAGUE_AVG_GOALS'])
s2, _ = apply_biases(s, cfg)
strengths = get_strengths(s2)

# 1000 sims avec keep_brackets=200
res = run_monte_carlo(strengths, cfg['LEAGUE_AVG_GOALS'],
                      n_sims=1000, seed=42, track_team='Tunisia',
                      batch_size=5000, keep_sample=True, keep_brackets=200)

print(f"Brackets stockes: {len(res.get('all_brackets', []))}")

# Tester chaque fonction
crazy = crazy_match_stories(res, top_n=10, min_goals=5)
print(f"\nCRAZY MATCH STORIES ({len(crazy)}):")
for c in crazy[:5]:
    print(f"  #{c['sim_id']:3d} {c['stage']:3s} {c['team_a']:20s} {c['score']:4s} {c['team_b']:20s} (p={c['p_winner']:.2f}, total={c['total_goals']} buts)")

upsets = signature_upsets(res, threshold_p=0.20, top_n=10)
print(f"\nSIGNATURE UPSETS ({len(upsets)}):")
for u in upsets[:5]:
    print(f"  #{u['sim_id']:3d} {u['stage']:3s} {u['winner']:20s} bat {u['loser']:20s} {u['score']:4s} (p={u['p_winner']:.2f})")

tun_paths = tunisia_paths(res, track_team='Tunisia', max_paths=10)
print(f"\nTUNISIA PATHS ({len(tun_paths)}):")
for p in tun_paths[:5]:
    res_str = "GAGNE" if p['tunisia_won'] else "PERD"
    print(f"  #{p['sim_id']:3d} {p['stage']:3s} vs {p['opponent']:20s} {p['score']:4s} ({res_str}, p={p['p_tunisia']:.2f})")

tun_hl = tunisia_highlights(res, track_team='Tunisia')
print(f"\nTUNISIA HIGHLIGHTS:")
print(f"  Victoires totales en phases finales: {tun_hl['tunisia_wins']['total']}")
print(f"  Defaites totales en phases finales : {tun_hl['tunisia_losses']['total']}")
if tun_hl['tunisia_wins']['most_improbable']:
    print(f"  Victoire la plus improbable:")
    w = tun_hl['tunisia_wins']['most_improbable'][0]
    print(f"    #{w['sim_id']} {w['stage']} vs {w['opponent']} {w['score']} (p={w['p_tunisia']:.2f})")

# Sauvegarder
out_dir = 'outputs/stories'
os.makedirs(out_dir, exist_ok=True)
summary = save_rich_stories(res, out_dir, track_team='Tunisia')
print(f"\nSAVED to {out_dir}:")
print(f"  {summary}")
print(f"\nFichiers crees:")
for f in sorted(os.listdir(out_dir)):
    fp = os.path.join(out_dir, f)
    if os.path.isfile(fp):
        print(f"  {f} ({os.path.getsize(fp)} bytes)")

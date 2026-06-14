"""Test multi-echelles du pipeline."""
import sys, os, time
sys.path.insert(0, '.')
import yaml, pandas as pd, numpy as np

from simulation.trainer import fit_strengths
from simulation.match_engine import get_strengths
from simulation.biases import apply_biases
from simulation.simulator import (
    run_monte_carlo, results_to_dataframes, build_scenarios,
    adaptive_batch_size,
)
from data.build_flags import load_mapping
from analysis.visualizations import generate_all_assets
from analysis.stories import save_stories

cfg = yaml.safe_load(open('config.yaml'))
df = pd.read_csv('data/matches_weighted.csv')
s = fit_strengths(df, decay_attack=cfg['ATTACK_DECAY'], decay_defense=cfg['DEFENSE_DECAY'], league_avg_goals=cfg['LEAGUE_AVG_GOALS'])
s2, bias_map = apply_biases(s, cfg)
strengths = get_strengths(s2)
print(f"Biases applied to {len(bias_map)} teams")

mapping = load_mapping('flags/teams_mapping.csv')

for n in [10, 1000, 5000]:
    bs = adaptive_batch_size(n)
    print(f"\n=== Testing {n} sims (batch={bs}) ===")
    t0 = time.time()
    res = run_monte_carlo(strengths, cfg['LEAGUE_AVG_GOALS'], n_sims=n, seed=42,
                          batch_size=bs, keep_sample=True, track_team='Tunisia')
    elapsed = time.time() - t0
    print(f"  elapsed: {elapsed:.2f}s ({n/elapsed:.0f} sims/s)")
    tun = res['tunisia_summary']
    print(f"  Tunisia: qualif={tun['pct_qualification']:.1f}% R32={tun['pct_R32']:.1f}% titre={tun['pct_champion']:.3f}%")
    cs = res['champion_probs']
    top3 = sorted(cs.items(), key=lambda x: -x[1])[:3]
    print(f"  Top 3: {[(t, f'{100*p:.1f}%') for t, p in top3]}")
    most, chaos = build_scenarios(res, res['sample_sim']['group_results'])
    print(f"  Most probable champion: {most['champion']}")
    if chaos:
        print(f"  Chaos champion: {chaos['champion']} (upsets={len(chaos.get('upset_matches',[]))})")

print("\n=== Testing 100000 sims (full) ===")
bs = adaptive_batch_size(100000)
print(f"  Adaptive batch size: {bs}")
t0 = time.time()
res = run_monte_carlo(strengths, cfg['LEAGUE_AVG_GOALS'], n_sims=100000, seed=42,
                      batch_size=bs, keep_sample=True, track_team='Tunisia')
elapsed = time.time() - t0
print(f"  elapsed: {elapsed:.2f}s ({100000/elapsed:.0f} sims/s)")
tun = res['tunisia_summary']
print(f"  Tunisia 100k: qualif={tun['pct_qualification']:.1f}% titre={tun['pct_champion']:.4f}%")
cs = res['champion_probs']
top5 = sorted(cs.items(), key=lambda x: -x[1])[:5]
print(f"  Top 5: {[(t, f'{100*p:.2f}%') for t, p in top5]}")

# Save outputs at 100k
os.makedirs('outputs/csv', exist_ok=True)
os.makedirs('outputs/simulations', exist_ok=True)
os.makedirs('outputs/stories', exist_ok=True)
s2.to_csv('outputs/csv/team_strength_biased.csv', index=False)
d = results_to_dataframes(res)
d['champion'].to_csv('outputs/csv/champion_distribution.csv', index=False)
d['qualification'].to_csv('outputs/csv/qualification_probs.csv', index=False)
d['stages'].to_csv('outputs/csv/stage_reach_probs.csv', index=False)
pd.DataFrame([{'team': t, 'bias': b} for t, b in bias_map.items()]).to_csv('outputs/csv/team_biases_applied.csv', index=False)
most, chaos = build_scenarios(res, res['sample_sim']['group_results'])
with open('outputs/csv/most_probable_scenario.json', 'w', encoding='utf-8') as f:
    import json
    json.dump(most, f, indent=2, default=str)
if chaos:
    with open('outputs/csv/chaos_scenario.json', 'w', encoding='utf-8') as f:
        json.dump(chaos, f, indent=2, default=str)
save_stories(res, 'outputs/stories')
print("\n=== Generating Instagram assets ===")
files = generate_all_assets(res, s2, mapping, 'assets/charts')
print(f"  {len(files)} assets generated")

"""
baseline.py - Capture les métriques clés avant/après corrections.
Usage : python baseline.py [N_SIMS] [LABEL]
"""
import sys
import os
import time
import json

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

import yaml
import numpy as np
import pandas as pd

from simulation.trainer import fit_strengths
from simulation.match_engine import get_strengths
from simulation.biases import apply_biases
from simulation.simulator import run_monte_carlo, results_to_dataframes
from analysis.stories import save_stories


def main(n_sims=1000, label="baseline"):
    cfg = yaml.safe_load(open(os.path.join(ROOT, "config.yaml")))
    df = pd.read_csv(os.path.join(ROOT, "data", "matches_weighted.csv"))
    s = fit_strengths(
        df,
        decay_attack=cfg.get("ATTACK_DECAY", 0.05),
        decay_defense=cfg.get("DEFENSE_DECAY", 0.05),
        league_avg_goals=cfg.get("LEAGUE_AVG_GOALS", 1.35),
    )
    s2, bias_map = apply_biases(s, cfg)
    strengths = get_strengths(s2)

    t0 = time.time()
    res = run_monte_carlo(
        strengths, cfg.get("LEAGUE_AVG_GOALS", 1.35),
        n_sims=n_sims, seed=42, track_team="Tunisia",
        batch_size=min(5000, n_sims), keep_sample=True,
    )
    elapsed = time.time() - t0

    tun = res["tunisia_summary"]
    cs = res["champion_probs"]
    top3 = sorted(cs.items(), key=lambda x: -x[1])[:3]
    top5 = sorted(cs.items(), key=lambda x: -x[1])[:5]

    def _team_metrics(name):
        quals = res.get("qualification_probs", {}).get(name, 0)
        stages = res.get("stage_reach_probs", {})
        return {
            "qualif_pct": round(100 * quals, 2),
            "R32_pct": round(100 * stages.get("R32", {}).get(name, 0), 2),
            "R16_pct": round(100 * stages.get("R16", {}).get(name, 0), 2),
            "QF_pct": round(100 * stages.get("QF", {}).get(name, 0), 2),
            "SF_pct": round(100 * stages.get("SF", {}).get(name, 0), 2),
            "F_pct": round(100 * stages.get("F", {}).get(name, 0), 2),
            "WINNER_pct": round(100 * cs.get(name, 0), 4),
        }

    metrics = {
        "label": label,
        "n_sims": n_sims,
        "elapsed_sec": round(elapsed, 2),
        "sims_per_sec": round(n_sims / elapsed, 1),
        "tunisia": _team_metrics("Tunisia"),
        "france": _team_metrics("France"),
        "top3_champions": [(t, round(100 * p, 2)) for t, p in top3],
        "top5_champions": [(t, round(100 * p, 2)) for t, p in top5],
        "upset_count_total": res.get("upset_count_total", 0),
        "chaos_score": round(res.get("chaos_score", 0), 2),
        "mean_goals_per_sim": round(float(np.mean(res["goals_total"])), 1),
    }

    out_path = os.path.join(ROOT, "outputs", f"baseline_{label}.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print(f"\n=== BASELINE [{label}] : n={n_sims} sims ===")
    print(f"Elapsed: {elapsed:.2f}s ({n_sims/elapsed:.0f} sims/s)")
    fr = metrics["france"]
    print(f"France  : qualif={fr['qualif_pct']:.2f}% R32={fr['R32_pct']:.2f}% "
          f"R16={fr['R16_pct']:.2f}% QF={fr['QF_pct']:.2f}% "
          f"SF={fr['SF_pct']:.2f}% F={fr['F_pct']:.2f}% "
          f"WINNER={fr['WINNER_pct']:.4f}%")
    print(f"Tunisie : qualif={tun.get('pct_qualification',0):.2f}% "
          f"R32={tun.get('pct_R32',0):.2f}% "
          f"R16={tun.get('pct_R16',0):.2f}% "
          f"QF={tun.get('pct_QF',0):.2f}% "
          f"SF={tun.get('pct_SF',0):.2f}% "
          f"F={tun.get('pct_F',0):.2f}% "
          f"WINNER={tun.get('pct_champion',0):.4f}%")
    print(f"Top 3   : {top3}")
    print(f"Upsets  : {res.get('upset_count_total', 0)}")
    print(f"Goals/sim: {np.mean(res['goals_total']):.1f}")
    print(f"Saved   : {out_path}")
    return metrics


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    label = sys.argv[2] if len(sys.argv) > 2 else "baseline"
    main(n, label)

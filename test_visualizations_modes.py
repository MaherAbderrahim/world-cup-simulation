"""
test_visualizations_modes.py - Test end-to-end des 3 modes + generation des visuels Instagram.

Execute les 3 modes et produit 4 visuels dans outputs/visuals/ :
- mode1_probabilistic.png : KPIs probabilistes (France)
- mode2_most_likely_group_I.png : groupe I detaille
- mode2_most_likely_bracket.png : bracket R32 -> F
- mode3_variance.png : une simulation reelle
"""

import os
import sys
import time
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data.qualified_teams_2026 import WC_2026_GROUPS
from simulation.trainer import fit_strengths
from simulation.biases import apply_biases
from simulation.simulation_modes import run_mode_1_probabilistic, run_mode_2_most_likely, run_mode_3_variance
from analysis.visualizations_modes import (
    render_mode_1_probabilistic,
    render_mode_2_group_stage,
    render_knockout_bracket_left_right,
    render_mode_3_variance,
)
import pandas as pd

OUT = os.path.join(os.path.dirname(__file__), "outputs", "visuals")
os.makedirs(OUT, exist_ok=True)

TRACK = "France"
N_SIMS = 2000


def main():
    print("=" * 70)
    print("TEST VISUALIZATIONS MODES - 3 MODES DE SIMULATION")
    print("=" * 70)
    t0 = time.time()

    # 1. Charge forces
    print("\n[1/5] Training strengths...")
    with open(os.path.join(os.path.dirname(__file__), "config.yaml"), "r") as f:
        config = yaml.safe_load(f)
    raw = fit_strengths(pd.read_csv(os.path.join(os.path.dirname(__file__), "data", "matches_weighted.csv")))
    biased_df, bias_map = apply_biases(raw, config["TEAM_BIASES"])
    biased = {row["team"]: {"attack": row["attack"], "defense": row["defense"]}
              for _, row in biased_df.iterrows()}
    print(f"  -> {len(biased)} teams calibrees")

    # 2. Charge mapping flags
    mapping_path = os.path.join(os.path.dirname(__file__), "flags", "teams_mapping.csv")
    mapping_df = pd.read_csv(mapping_path) if os.path.exists(mapping_path) else None
    print(f"  -> {len(mapping_df) if mapping_df is not None else 0} flags mappees")

    # 3. Mode 1 - Probabilistic
    print(f"\n[2/5] MODE 1 - PROBABILISTIC ({N_SIMS} sims)...")
    m1 = run_mode_1_probabilistic(
        biased, 1.35, n_sims=N_SIMS, seed=42, batch_size=500
    )
    print(f"  -> {m1['n_sims']} sims terminees en {m1['elapsed_sec']:.1f}s")
    print(f"  -> {TRACK} qualif : {100*m1['qualification_probs'].get(TRACK, 0):.1f}%")
    print(f"  -> {TRACK} R32 : {100*m1['stage_reach_probs']['R32'].get(TRACK, 0):.1f}%")
    print(f"  -> {TRACK} champion : {100*m1['champion_probs'].get(TRACK, 0):.2f}%")
    top3 = sorted(m1["champion_probs"].items(), key=lambda x: -x[1])[:3]
    print(f"  -> Top 3 : {[(t, f'{100*p:.2f}%') for t, p in top3]}")

    # 4. Mode 2 - Most Likely (from mode 1 finals)
    print(f"\n[3/5] MODE 2 - MOST LIKELY...")
    m2 = run_mode_2_most_likely(m1, biased)
    print(f"  -> Champion most-likely : {m2['champion']}")
    in_bracket = any(
        TRACK in (mm["team_a"], mm["team_b"])
        for st in m2["bracket"] for mm in m2["bracket"][st]
    )
    print(f"  -> {TRACK} dans le bracket most-likely : {in_bracket}")
    for L, info in m2["group_results"].items():
        for pos, (t, st) in enumerate(info["standings"]):
            if t == TRACK:
                print(f"  -> {TRACK} : Groupe {L}, {pos+1}{'er' if pos==0 else 'e'}, {st['pts']} pts, GD {st['gf']-st['ga']:+d}")
                break
        else:
            continue
        break

    # 5. Mode 3 - Variance (from mode 1 finals)
    print(f"\n[4/5] MODE 3 - VARIANCE...")
    m3 = run_mode_3_variance(m1, mode="chaos", seed=99)
    print(f"  -> Champion variance : {m3['champion']}")
    # Stade atteint par France
    from simulation.tournament_engine import STAGE_ORDER
    reached = "Groupes"
    for stage in STAGE_ORDER:
        for mm in m3["bracket"].get(stage, []):
            if TRACK in (mm["team_a"], mm["team_b"]):
                won = (mm["winner"] == "home" and mm["team_a"] == TRACK) or \
                      (mm["winner"] == "away" and mm["team_b"] == TRACK)
                if won:
                    reached = stage
    print(f"  -> {TRACK} a atteint : {reached}")

    # 6. Generation des visuels Instagram
    print(f"\n[5/5] GENERATION DES VISUELS INSTAGRAM...")
    out1 = os.path.join(OUT, "mode1_probabilistic.png")
    render_mode_1_probabilistic(m1, mapping_df, out1, track_team=TRACK)
    print(f"  -> {out1}")

    out2 = os.path.join(OUT, "mode2_most_likely_group_I.png")
    render_mode_2_group_stage(m2, mapping_df, out2, focus_group="I")
    print(f"  -> {out2}")

    out2b = os.path.join(OUT, "mode2_most_likely_bracket.png")
    render_knockout_bracket_left_right(
        m2["bracket"], mapping_df, out2b,
        title="MODE 2 - BRACKET MOST LIKELY", track_team=TRACK
    )
    print(f"  -> {out2b}")

    out3 = os.path.join(OUT, "mode3_variance.png")
    # Trouver le groupe de France dans la sim variance
    grp_letter = None
    for L, info in m3["group_results"].items():
        for t, _ in info["standings"]:
            if t == TRACK:
                grp_letter = L
                break
        if grp_letter:
            break
    render_mode_3_variance(
        m3, mapping_df, out3,
        mode_label="VARIANCE - CHAMPION",
        track_team=TRACK, track_group_letter=grp_letter
    )
    print(f"  -> {out3}")

    elapsed = time.time() - t0
    print(f"\n{'='*70}")
    print(f"TERMINE en {elapsed:.1f}s")
    print(f"Visuels dans : {OUT}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()

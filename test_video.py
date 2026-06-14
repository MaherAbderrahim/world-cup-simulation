"""
test_video.py - Test rapide du pipeline video sans export MP4.

Genere les frames cles (une par phase) pour validation visuelle.
"""
import os
import sys
import time
import yaml
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from simulation.trainer import fit_strengths
from simulation.biases import apply_biases
from simulation.simulation_modes import run_mode_1_probabilistic, run_mode_2_most_likely
from video.timeline import build_timeline_from_sim, expand_timeline_to_frames
from video.frames import render_frame, W, H


def main():
    print("=" * 70)
    print("TEST VIDEO PIPELINE - generation de frames cles")
    print("=" * 70)

    # Setup
    print("\n[1/4] Loading setup...")
    cfg = yaml.safe_load(open("config.yaml"))
    raw = fit_strengths(pd.read_csv("data/matches_weighted.csv"))
    df, _ = apply_biases(raw, cfg["TEAM_BIASES"])
    strengths = {row["team"]: {"attack": row["attack"], "defense": row["defense"]}
                 for _, row in df.iterrows()}
    from data.qualified_teams_2026 import WC_2026_GROUPS
    mapping_df = pd.read_csv("flags/teams_mapping.csv")

    print(f"  -> {len(strengths)} teams calibrees")
    print(f"  -> {len(mapping_df)} flags mappees")

    # Mode 1
    print(f"\n[2/4] Mode 1 - Probabilistic (2000 sims)...")
    t0 = time.time()
    m1 = run_mode_1_probabilistic(strengths, 1.35, n_sims=2000, seed=42, batch_size=500)
    print(f"  -> {time.time() - t0:.1f}s")

    # Mode 2
    print(f"\n[3/4] Mode 2 - Most Likely...")
    sim = run_mode_2_most_likely(m1, strengths)
    print(f"  -> Champion: {sim['champion']}")
    print(f"  -> Runner-up: {sim['runner_up']}")

    # Render frames cles
    print(f"\n[4/4] Rendering key frames...")
    timeline = build_timeline_from_sim(sim, target_duration=22.0)
    frame_states = expand_timeline_to_frames(timeline)
    fps = 30

    # Frames cles a capturer
    keyframes = [
        (int(0.5 * fps), 15, "00_hook"),
        (int(3.2 * fps), 96, "01_intro_groups_complete"),
        (int(4.5 * fps), 135, "02_matchday1_results"),
        (int(6.0 * fps), 180, "03_matchday2_results"),
        (int(7.5 * fps), 225, "04_matchday3_results"),
        (int(9.0 * fps), 270, "05_standings_final"),
        (int(9.8 * fps), 294, "06_transition"),
        (int(10.8 * fps), 324, "07_bracket_reveal"),
        (int(12.0 * fps), 360, "08_R32_results"),
        (int(14.0 * fps), 420, "09_R16_results"),
        (int(15.8 * fps), 474, "10_QF_results"),
        (int(17.2 * fps), 516, "11_SF_results"),
        (int(18.8 * fps), 564, "12_F_results"),
        (int(20.5 * fps), 615, "13_champion"),
    ]

    out_dir = os.path.join("outputs", "video_frames")
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    for frame_idx, name_suffix, label in keyframes:
        if frame_idx >= len(frame_states):
            continue
        state = frame_states[frame_idx]
        t = frame_idx / fps
        img = render_frame(t, sim, mapping_df, state)
        out_path = os.path.join(out_dir, f"frame_{name_suffix:03d}_{label}.png")
        img.save(out_path, "PNG")
        print(f"  -> {out_path} ({img.size})")
    print(f"  -> Total : {time.time() - t0:.1f}s")
    print(f"\nTermine. {len(keyframes)} frames generees dans {out_dir}")


if __name__ == "__main__":
    main()

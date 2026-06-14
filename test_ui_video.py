"""
test_ui_video.py - Test d'integration des fonctions video pour l'UI Streamlit.

Verifie que build_sim_for_video, render_video_to_bytes et make_thumbnail_from_sim
fonctionnent correctement avec les resultats d'une simulation reelle.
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
from simulation.match_engine import get_strengths
from simulation.simulation_modes import run_mode_1_probabilistic
from video.ui_integration import (
    build_sim_for_video, render_video_to_bytes, make_thumbnail_from_sim
)


def main():
    print("=" * 70)
    print("TEST UI VIDEO INTEGRATION")
    print("=" * 70)

    # 1. Setup
    print("\n[1/5] Setup (training + flags)...")
    cfg = yaml.safe_load(open("config.yaml"))
    raw = fit_strengths(pd.read_csv("data/matches_weighted.csv"))
    df, _ = apply_biases(raw, cfg["TEAM_BIASES"])
    strengths_df = df
    strengths = get_strengths(strengths_df)
    mapping_df = pd.read_csv("flags/teams_mapping.csv")
    print(f"  -> {len(strengths)} teams, {len(mapping_df)} flags")

    # 2. Mode 1
    print("\n[2/5] Mode 1 - Probabilistic (1000 sims)...")
    t0 = time.time()
    m1 = run_mode_1_probabilistic(strengths, 1.35, n_sims=1000, seed=42, batch_size=500)
    print(f"  -> {time.time() - t0:.1f}s, France qualif: {100*m1['qualification_probs'].get('France', 0):.1f}%")

    # 3. Build sim for video (mode 2 = most_likely)
    print("\n[3/5] Build sim for video (mode=most_likely)...")
    t0 = time.time()
    sim_video = build_sim_for_video(m1, "most_likely", "random", strengths, league_avg=1.35, seed=42)
    print(f"  -> {time.time() - t0:.1f}s, Champion: {sim_video['champion']}, Runner-up: {sim_video['runner_up']}")

    # 4. Thumbnail
    print("\n[4/5] Generate thumbnail...")
    t0 = time.time()
    thumb = make_thumbnail_from_sim(sim_video, mapping_df)
    out_thumb = os.path.join("outputs", "visuals", "test_thumbnail.png")
    os.makedirs(os.path.dirname(out_thumb), exist_ok=True)
    thumb.save(out_thumb, "PNG")
    print(f"  -> {time.time() - t0:.2f}s, {thumb.size} -> {out_thumb}")

    # 5. Render small video (5s, 24fps = 120 frames - quick test)
    print("\n[5/5] Render small MP4 (5s @ 24fps = 120 frames)...")
    progress_msgs = []
    def prog(pct, msg):
        progress_msgs.append((pct, msg))
    def log(msg):
        print(f"  [LOG] {msg}")

    t0 = time.time()
    video_bytes = render_video_to_bytes(
        sim_video, mapping_df,
        target_duration=5.0, fps=24,
        progress_callback=prog, log_callback=log,
    )
    elapsed = time.time() - t0
    out_mp4 = os.path.join("outputs", "videos", "test_ui_integration.mp4")
    os.makedirs(os.path.dirname(out_mp4), exist_ok=True)
    with open(out_mp4, "wb") as f:
        f.write(video_bytes)
    print(f"  -> {elapsed:.1f}s, {len(video_bytes) / 1024:.0f} KB -> {out_mp4}")
    print(f"  -> Progress updates: {len(progress_msgs)} (last: {progress_msgs[-1]})")

    print(f"\n{'='*70}")
    print("OK - Integration UI video fonctionnelle")
    print(f"  Thumbnail: {out_thumb}")
    print(f"  Video: {out_mp4} ({len(video_bytes) / 1024:.0f} KB)")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()

"""
video/main.py - Orchestrateur principal pour generer une video Reel/TikTok.

Usage:
    python -m video.main                          # sim par defaut
    python -m video.main --n-sims 2000 --seed 42  # sim custom
    python -m video.main --mode variance          # mode 3 (chaos) au lieu de most-likely
    python -m video.main --variant chaos          # sim la plus improbable
"""
import argparse
import os
import sys
import time
import yaml
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from simulation.trainer import fit_strengths
from simulation.biases import apply_biases
from simulation.simulation_modes import run_mode_1_probabilistic, run_mode_2_most_likely, run_mode_3_variance
from video.timeline import build_timeline_from_sim, expand_timeline_to_frames
from video.frames import render_frame, W, H


def load_setup(n_sims=2000, seed=42):
    """Charge strengths + groups + mapping."""
    cfg = yaml.safe_load(open(os.path.join(ROOT, "config.yaml")))
    raw = fit_strengths(pd.read_csv(os.path.join(ROOT, "data", "matches_weighted.csv")))
    df, _ = apply_biases(raw, cfg["TEAM_BIASES"])
    strengths = {row["team"]: {"attack": row["attack"], "defense": row["defense"]}
                 for _, row in df.iterrows()}
    from data.qualified_teams_2026 import WC_2026_GROUPS
    mapping_path = os.path.join(ROOT, "flags", "teams_mapping.csv")
    mapping_df = pd.read_csv(mapping_path) if os.path.exists(mapping_path) else None
    return strengths, WC_2026_GROUPS, mapping_df, cfg


def build_sim(strengths, groups, n_sims, seed, mode="most_likely", variant="chaos"):
    """Construit la simulation a utiliser pour la video."""
    print(f"[1/3] Mode 1 - {n_sims} sims...")
    m1 = run_mode_1_probabilistic(strengths, 1.35, n_sims=n_sims, seed=seed,
                                    batch_size=500)
    if mode == "probabilistic":
        return m1  # not a sim, but the user can pass finals later
    if mode == "most_likely":
        print(f"[2/3] Mode 2 - Most likely tournament...")
        m2 = run_mode_2_most_likely(m1, strengths)
        return m2
    if mode == "variance":
        print(f"[2/3] Mode 3 - Variance ({variant})...")
        return run_mode_3_variance(m1, mode=variant)
    raise ValueError(f"Unknown mode: {mode}")


def render_video_frames(sim, mapping_df, target_duration=22.0, fps=30):
    """Rend toutes les frames de la video."""
    from video.timeline import build_timeline_from_sim
    timeline = build_timeline_from_sim(sim, target_duration=target_duration)
    frame_states = expand_timeline_to_frames(timeline)
    print(f"[3/3] Rendering {len(frame_states)} frames @ {fps}fps "
          f"({timeline.total_duration:.1f}s, 9:16 {W}x{H})...")
    frames = []
    t0 = time.time()
    for i, state in enumerate(frame_states):
        t = i / fps
        img = render_frame(t, sim, mapping_df, state)
        # Convert to numpy array for moviepy
        frames.append(img)
        if (i + 1) % 30 == 0:
            elapsed = time.time() - t0
            pct = (i + 1) / len(frame_states) * 100
            eta = elapsed * (len(frame_states) - i - 1) / (i + 1)
            print(f"  {i + 1}/{len(frame_states)} ({pct:.0f}%) - {elapsed:.1f}s - ETA {eta:.1f}s")
    return frames, timeline.total_duration


def export_video(frames, duration, fps, out_path):
    """Exporte les frames en MP4 via MoviePy."""
    from moviepy import ImageSequenceClip
    print(f"\nExporting MP4 -> {out_path}")
    # Convert PIL to numpy
    import numpy as np
    arrays = [np.array(f.convert("RGB")) for f in frames]
    clip = ImageSequenceClip(arrays, fps=fps)
    clip.write_videofile(out_path, codec="libx264", audio=False, bitrate="8000k",
                          preset="medium", threads=4, logger=None)
    return out_path


def main():
    parser = argparse.ArgumentParser(description="Generate WC 2026 simulation video")
    parser.add_argument("--n-sims", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mode", choices=["probabilistic", "most_likely", "variance"],
                        default="most_likely")
    parser.add_argument("--variant", choices=["random", "chaos", "median", "best"],
                        default="chaos")
    parser.add_argument("--duration", type=float, default=22.0, help="Target duration (s)")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    if args.out is None:
        out_dir = os.path.join(ROOT, "outputs", "videos")
        os.makedirs(out_dir, exist_ok=True)
        args.out = os.path.join(out_dir, f"wc2026_{args.mode}_{args.variant}_{args.n_sims}.mp4")

    print("=" * 70)
    print("VIDEO GENERATOR - FIFA World Cup 2026 Simulation")
    print("=" * 70)
    print(f"Mode: {args.mode}, variant: {args.variant}, n_sims: {args.n_sims}")
    print(f"Output: {args.out}")
    print()

    strengths, groups, mapping_df, cfg = load_setup(args.n_sims, args.seed)
    sim = build_sim(strengths, groups, args.n_sims, args.seed, args.mode, args.variant)

    if args.mode == "probabilistic":
        print("Mode probabilistic n'est pas une sim. Utiliser most_likely ou variance.")
        return

    print(f"  -> Champion: {sim.get('champion', '?')}")
    print(f"  -> Runner-up: {sim.get('runner_up', '?')}")

    frames, duration = render_video_frames(sim, mapping_df, args.duration, args.fps)
    export_video(frames, duration, args.fps, args.out)
    print(f"\nTermine! Video: {args.out}")
    print(f"  Duree: {duration:.1f}s, {len(frames)} frames @ {args.fps}fps")
    print(f"  Format: 9:16 (1080x1920)")
    return args.out


if __name__ == "__main__":
    main()

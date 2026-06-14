"""
video/ui_integration.py - Helpers pour integrer le rendu video dans Streamlit.

Fonctions :
- build_sim_for_video : construit la sim (mode 2 ou 3) depuis les resultats en cache
- render_video_to_bytes : rend les frames + exporte en MP4, retourne les bytes
- progress_callback : callback compatible avec Streamlit progress bar
"""
from __future__ import annotations
import io
import os
import time
import tempfile
import numpy as np
import pandas as pd

from video.timeline import build_timeline_from_sim, expand_timeline_to_frames
from video.frames import render_frame, W, H


def build_sim_for_video(results, mode, variant, strengths, league_avg=1.35, seed=42):
    """Construit la sim a utiliser pour la video depuis les resultats en cache.

    Args:
        results: sortie de run_monte_carlo
        mode: "most_likely" ou "variance"
        variant: pour mode=variance ("random", "chaos", "median", "best")
        strengths: dict {team: {attack, defense}}
        league_avg: moyenne de buts
        seed: pour random

    Returns: sim complet
    """
    if mode == "most_likely":
        from simulation.most_probable import build_most_probable
        return build_most_probable(results, strengths)
    if mode == "variance":
        from simulation.simulation_modes import run_mode_3_variance
        return run_mode_3_variance(results, mode=variant, seed=seed)
    raise ValueError(f"Unknown mode: {mode}")


def render_video_to_bytes(sim, mapping_df, target_duration=20.0, fps=30,
                            progress_callback=None, log_callback=None):
    """Rend les frames + exporte en MP4. Retourne les bytes du MP4.

    Args:
        sim: simulation complete
        mapping_df: dataframe mapping team -> flag
        target_duration: duree en secondes
        fps: frames par seconde
        progress_callback: fn(pct, msg) pour Streamlit
        log_callback: fn(msg) pour Streamlit

    Returns: bytes du MP4
    """
    if log_callback:
        log_callback(f"Construction timeline ({target_duration}s, {fps}fps)...")
    timeline = build_timeline_from_sim(sim, target_duration=target_duration)
    frame_states = expand_timeline_to_frames(timeline)
    total = len(frame_states)
    if log_callback:
        log_callback(f"Rendering {total} frames...")

    frames = []
    t0 = time.time()
    for i, state in enumerate(frame_states):
        t = i / fps
        img = render_frame(t, sim, mapping_df, state)
        frames.append(img)
        if progress_callback and (i + 1) % 30 == 0:
            elapsed = time.time() - t0
            eta = elapsed * (total - i - 1) / (i + 1) if i > 0 else 0
            progress_callback(
                int(100 * (i + 1) / total),
                f"Frame {i + 1}/{total} - {elapsed:.0f}s - ETA {eta:.0f}s"
            )
    if progress_callback:
        progress_callback(90, "Frames OK - export MP4...")

    if log_callback:
        log_callback(f"Export MP4 ({len(frames)} frames)...")
    # Convert PIL to numpy
    arrays = [np.array(f.convert("RGB")) for f in frames]
    from moviepy import ImageSequenceClip
    clip = ImageSequenceClip(arrays, fps=fps)
    # Ecrit dans un buffer en memoire
    buf = io.BytesIO()
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
            tmp_path = tmp.name
        clip.write_videofile(tmp_path, codec="libx264", audio=False,
                              bitrate="8000k", preset="medium", threads=4, logger=None)
        with open(tmp_path, "rb") as f:
            data = f.read()
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except Exception:
                pass
    if progress_callback:
        progress_callback(100, f"Termine - {len(data) / 1024 / 1024:.1f} MB")
    if log_callback:
        log_callback(f"MP4 genere: {len(data) / 1024 / 1024:.1f} MB")
    return data


def make_thumbnail_from_sim(sim, mapping_df, frame_index=None):
    """Genere un thumbnail (1 frame du champion par exemple)."""
    from video.timeline import build_timeline_from_sim, expand_timeline_to_frames
    timeline = build_timeline_from_sim(sim, target_duration=22.0)
    frame_states = expand_timeline_to_frames(timeline)
    # Pick the champion frame (last one)
    if frame_index is None:
        frame_index = len(frame_states) - 30  # ~1s avant la fin
    if frame_index >= len(frame_states):
        frame_index = len(frame_states) - 1
    state = frame_states[frame_index]
    t = frame_index / timeline.fps
    img = render_frame(t, sim, mapping_df, state)
    return img

"""
World Cup Simulation Studio - Streamlit UI
7 pages : Overview / Group Probabilities / Tournament Outcomes /
Tunisia Path / Most Likely / Chaos / Downloads
"""

from __future__ import annotations
import os
import sys
import time
import json
import yaml
import numpy as np
import pandas as pd
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from data.qualified_teams_2026 import WC_2026_GROUPS, all_teams
from data.build_flags import load_mapping
from simulation.trainer import fit_strengths
from simulation.match_engine import get_strengths
from simulation.biases import apply_biases, get_bias_map
from simulation.simulator import (
    run_monte_carlo, results_to_dataframes, build_scenarios,
    adaptive_batch_size,
)
from analysis.stories import save_stories
from analysis.stories_v2 import save_rich_stories
from analysis.visualizations import (
    strength_barh, champion_pie, tunisia_funnel, group_heatmap, bracket_sankey,
    qualification_barh, win_probability_histogram, stage_distribution,
    generate_all_assets,
)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
CONFIG_PATH = os.path.join(ROOT, "config.yaml")
DATA_CSV = os.path.join(ROOT, "data", "matches_weighted.csv")
STRENGTHS_CSV = os.path.join(ROOT, "outputs", "csv", "team_strength.csv")
STRENGTHS_BIASED_CSV = os.path.join(ROOT, "outputs", "csv", "team_strength_biased.csv")
ASSETS_DIR = os.path.join(ROOT, "assets", "charts")
STORIES_DIR = os.path.join(ROOT, "outputs", "stories")
OUT_SIM_DIR = os.path.join(ROOT, "outputs", "simulations")
OUT_CSV_DIR = os.path.join(ROOT, "outputs", "csv")
FLAGS_CSV = os.path.join(ROOT, "flags", "teams_mapping.csv")


def load_config():
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


CSS = """
<style>
.stApp { background-color: #0e1117; color: #e6edf3; }
section[data-testid="stSidebar"] { background-color: #0b0e13; }
h1, h2, h3 { color: #e6edf3; }
.stMetric { background-color: #161b22; padding: 12px; border-radius: 12px; }
.stMetric label, .stMetric [data-testid="stMetricValue"] { color: #e6edf3 !important; }
[data-testid="stMarkdownContainer"] p, li { color: #d0d7de; }
.kpi-card { background: #161b22; border-radius: 12px; padding: 16px; border: 1px solid #21262d; }
.pill { background: #21262d; padding: 4px 10px; border-radius: 8px; }
</style>
"""

st.set_page_config(
    page_title="World Cup Simulation Studio",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Caching
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def get_strengths_cached(decay_attack, decay_defense, league_avg):
    df = pd.read_csv(DATA_CSV)
    s = fit_strengths(df, decay_attack=decay_attack, decay_defense=decay_defense,
                      league_avg_goals=league_avg)
    return s


@st.cache_data(show_spinner=False)
def get_mapping():
    return load_mapping(FLAGS_CSV)


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
if "results" not in st.session_state:
    st.session_state.results = None
if "strengths" not in st.session_state:
    st.session_state.strengths = None
if "logs" not in st.session_state:
    st.session_state.logs = []


def log(msg):
    ts = time.strftime("%H:%M:%S")
    st.session_state.logs.append(f"[{ts}] {msg}")


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
cfg = load_config()
bias_map_locked = get_bias_map(cfg)

st.sidebar.title("⚽ WC Sim Studio")
st.sidebar.caption("Monte Carlo - Coupe du Monde 2026")

st.sidebar.subheader("Parametres")
num_sims = st.sidebar.number_input("Nombre de simulations", min_value=0, max_value=100_000,
                                    value=int(cfg.get("NUM_SIMULATIONS", 10)),
                                    step=10)
seed = st.sidebar.number_input("Random seed",
                              value=int(cfg.get("RANDOM_SEED", 42)), step=1)
track_team = st.sidebar.selectbox("Equipe a tracker", all_teams(),
                                  index=all_teams().index(cfg.get("TRACK_TEAM", "Tunisia"))
                                  if cfg.get("TRACK_TEAM") in all_teams() else all_teams().index("Tunisia"))
show_flags = st.sidebar.toggle("Afficher les drapeaux", value=cfg.get("ENABLE_FLAGS", True))
save_outputs = st.sidebar.toggle("Sauvegarder outputs", value=cfg.get("SAVE_CSV", True))
verbose = st.sidebar.toggle("Mode debug (verbose)", value=False)

# Focus team mode (UI controllable)
st.sidebar.subheader("Focus Team Mode")
focus_enabled = st.sidebar.toggle("Activer focus team",
                                  value=cfg.get("FOCUS_TEAM_MODE", {}).get("enabled", False))
focus_team = st.sidebar.selectbox("Focus team",
                                  all_teams(),
                                  index=all_teams().index(cfg.get("FOCUS_TEAM_MODE", {}).get("team", "Tunisia"))
                                  if cfg.get("FOCUS_TEAM_MODE", {}).get("team") in all_teams() else all_teams().index("Tunisia"),
                                  disabled=not focus_enabled)
focus_bias = st.sidebar.slider("Bias override (focus team)", 0.80, 1.50,
                              float(cfg.get("FOCUS_TEAM_MODE", {}).get("bias_override", 1.05)),
                              0.01, disabled=not focus_enabled)

# Overrides
with st.sidebar.expander("Parametres avances"):
    decay_attack = st.slider("Attack decay", 0.0, 0.3,
                             float(cfg.get("ATTACK_DECAY", 0.05)), 0.01)
    decay_defense = st.slider("Defense decay", 0.0, 0.3,
                              float(cfg.get("DEFENSE_DECAY", 0.05)), 0.01)
    league_avg = st.slider("League avg goals", 0.5, 2.5,
                           float(cfg.get("LEAGUE_AVG_GOALS", 1.35)), 0.05)
    batch_size = st.slider("Batch size (0 = auto)", 0, 20_000,
                           int(cfg.get("BATCH_SIZE", 0)), 500)

st.sidebar.subheader("Biais equipes (locked)")
with st.sidebar.expander(f"{len(bias_map_locked)} biais configures"):
    for t, b in sorted(bias_map_locked.items()):
        sign = "+" if b >= 1.0 else "-"
        st.markdown(f"**{t}**: `{b}` {sign}")

run_btn = st.sidebar.button("Lancer la simulation", type="primary", use_container_width=True)
reload_btn = st.sidebar.button("Recharger cache", use_container_width=True)
if reload_btn:
    st.cache_data.clear()
    st.rerun()


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
def build_runtime_config():
    """Inject focus team mode into runtime config (UI override)."""
    rt_cfg = dict(cfg)
    rt_cfg["FOCUS_TEAM_MODE"] = {
        "enabled": focus_enabled,
        "team": focus_team,
        "bias_override": focus_bias,
    }
    return rt_cfg


def run_simulation():
    st.session_state.logs = []
    rt_cfg = build_runtime_config()
    bs = batch_size if batch_size > 0 else adaptive_batch_size(num_sims)
    log(f"Demarrage: {num_sims} runs, seed={seed}, track={track_team}, batch={bs}")
    if focus_enabled:
        log(f"Focus team mode: {focus_team} x{focus_bias}")
    strengths_df = get_strengths_cached(decay_attack, decay_defense, league_avg)
    strengths_biased, bias_map = apply_biases(strengths_df, rt_cfg)
    strengths = get_strengths(strengths_biased)
    progress = st.progress(0, text="Simulation en cours...")
    status = st.empty()

    def cb(i, n, t):
        pct = int(100 * i / n)
        progress.progress(pct, text=f"Simulation {i}/{n}  ({t:.1f}s)")

    results = run_monte_carlo(
        strengths, league_avg, n_sims=num_sims, seed=int(seed),
        track_team=track_team, batch_size=bs, on_progress=cb,
        keep_brackets=200, keep_sample=True,
    )
    progress.progress(100, text="Termine")
    log(f"Termine en {results['elapsed_sec']:.2f}s")

    if save_outputs:
        os.makedirs(OUT_SIM_DIR, exist_ok=True)
        os.makedirs(OUT_CSV_DIR, exist_ok=True)
        os.makedirs(STORIES_DIR, exist_ok=True)
        strengths_df.to_csv(STRENGTHS_CSV, index=False)
        strengths_biased.to_csv(STRENGTHS_BIASED_CSV, index=False)
        d = results_to_dataframes(results)
        d["champion"].to_csv(os.path.join(OUT_CSV_DIR, "champion_distribution.csv"), index=False)
        d["qualification"].to_csv(os.path.join(OUT_CSV_DIR, "qualification_probs.csv"), index=False)
        d["stages"].to_csv(os.path.join(OUT_CSV_DIR, "stage_reach_probs.csv"), index=False)
        # bias map
        pd.DataFrame([{"team": t, "bias": b} for t, b in bias_map.items()]).to_csv(
            os.path.join(OUT_CSV_DIR, "team_biases_applied.csv"), index=False
        )
        # scenarios
        if results.get("sample_sim"):
            most, chaos = build_scenarios(results, results["sample_sim"]["group_results"])
            with open(os.path.join(OUT_CSV_DIR, "most_probable_scenario.json"), "w", encoding="utf-8") as f:
                json.dump(most, f, indent=2, default=str)
            if chaos:
                with open(os.path.join(OUT_CSV_DIR, "chaos_scenario.json"), "w", encoding="utf-8") as f:
                    json.dump(chaos, f, indent=2, default=str)
        save_stories(results, STORIES_DIR)
        save_rich_stories(results, STORIES_DIR, track_team=track_team)
        log("Generation des assets Instagram...")
        mapping_df = get_mapping()
        files = generate_all_assets(results, strengths_biased, mapping_df, ASSETS_DIR)
        log(f"{len(files)} images generees dans assets/charts/")

    st.session_state.results = results
    st.session_state.strengths = strengths_biased
    st.session_state.bias_map = bias_map
    status.success(f"Simulation terminee en {results['elapsed_sec']:.2f}s")


if run_btn:
    run_simulation()


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("⚽ World Cup Simulation Studio")
st.caption("48 equipes - 12 groupes - R32 → Finale  |  Monte Carlo + Poisson + Biais")


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tabs = st.tabs([
    "🏠 Overview",
    "📊 Group Probabilities",
    "🏆 Tournament Outcomes",
    "🇹🇳 Tunisia Path",
    "⭐ Most Likely",
    "🔥 Chaos World Cup",
    "🎬 Video Reel",
    "⬇ Downloads",
])


def need_results():
    if st.session_state.results is None:
        st.info("Aucune simulation lancee. Configure les parametres dans la sidebar puis clique sur 'Lancer la simulation'.")
        return False
    return True


# ---------------------------------------------------------------------------
# Page 1 : Overview
# ---------------------------------------------------------------------------
with tabs[0]:
    st.header("Overview")
    if not need_results():
        pass
    else:
        res = st.session_state.results
        n = res["n_sims"]
        top_champ = max(res["champion_probs"].items(), key=lambda x: x[1])
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Simulations", f"{n:,}")
        c2.metric("Top champion", top_champ[0], f"{100 * top_champ[1]:.2f}%")
        c3.metric(f"{track_team} % titre", f"{res['tunisia_summary'].get('pct_champion', 0):.3f}%")
        c4.metric("Temps", f"{res['elapsed_sec']:.1f}s")
        c5.metric("Batch size", f"{res.get('batch_size', '?')}")
        c6, c7 = st.columns(2)
        with c6:
            st.subheader("Probabilites champion")
            st.plotly_chart(champion_pie(res), use_container_width=True)
        with c7:
            st.subheader("Top 15 force (biais applique)")
            st.plotly_chart(strength_barh(st.session_state.strengths, top_n=15),
                            use_container_width=True)


# ---------------------------------------------------------------------------
# Page 2 : Group Probabilities
# ---------------------------------------------------------------------------
with tabs[1]:
    st.header("Group Probabilities")
    if need_results():
        res = st.session_state.results
        mapping_df = get_mapping()
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Probabilite de qualification")
            top_n = st.slider("Top N", 8, 48, 24, key="qual_topn")
            st.plotly_chart(qualification_barh(res, top_n=top_n, mapping_df=mapping_df),
                            use_container_width=True)
        with c2:
            st.subheader("Distribution des probas de titre")
            st.plotly_chart(win_probability_histogram(res), use_container_width=True)
        st.subheader("Tableau de qualification")
        d = results_to_dataframes(res)
        st.dataframe(d["qualification"], use_container_width=True, height=500)


# ---------------------------------------------------------------------------
# Page 3 : Tournament Outcomes
# ---------------------------------------------------------------------------
with tabs[2]:
    st.header("Tournament Outcomes")
    if need_results():
        res = st.session_state.results
        mapping_df = get_mapping()
        c1, c2 = st.columns(2)
        with c1:
            top_n = st.slider("Top N", 5, 20, 10, key="out_topn")
            st.plotly_chart(stage_distribution(res, top_n=top_n), use_container_width=True)
        with c2:
            st.subheader("Match slots les plus decisifs")
            # Matchs avec winner tres serre (proches de 50/50)
            slot_probs = res.get("match_slot_winner_probs", {})
            tight = []
            for k, d in slot_probs.items():
                if len(d) >= 2:
                    top = max(d.values())
                    if 0.45 < top < 0.65:
                        tight.append((k, top, d))
            tight.sort(key=lambda x: abs(x[1] - 0.5))
            for k, top, d in tight[:8]:
                st.markdown(f"**{k}** - top winner: {max(d, key=d.get)} ({100*top:.1f}%)")
        st.subheader("Stats globales")
        c1, c2, c3 = st.columns(3)
        c1.metric("Upsets totaux", f"{res.get('upset_count_total', 0):,}")
        c2.metric("Buts moyens / sim", f"{np.mean(res['goals_total']):.1f}")
        c3.metric("Buts median / sim", f"{np.median(res['goals_total']):.0f}")


# ---------------------------------------------------------------------------
# Page 4 : Tunisia Path
# ---------------------------------------------------------------------------
with tabs[3]:
    st.header(f"{track_team} Path Explorer")
    if need_results():
        res = st.session_state.results
        tun = res["tunisia_summary"]
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Qualif", f"{tun.get('pct_qualification', 0):.1f}%")
        c2.metric("R32", f"{tun.get('pct_R32', 0):.1f}%")
        c3.metric("R16", f"{tun.get('pct_R16', 0):.1f}%")
        c4.metric("Finale", f"{tun.get('pct_F', 0):.2f}%")
        c5.metric("Titre", f"{tun.get('pct_champion', 0):.2f}%")
        c6, c7 = st.columns(2)
        with c6:
            st.plotly_chart(tunisia_funnel(tun), use_container_width=True)
        with c7:
            st.subheader(f"Matchs de {track_team} (sim exemple)")
            if res.get("sample_sim"):
                gr = res["sample_sim"]["group_results"]
                group_letter = None
                for L, info in gr.items():
                    if track_team in [t for t, _ in info["standings"]]:
                        group_letter = L
                        break
                if group_letter:
                    st.markdown(f"**Groupe {group_letter}**")
                    rows = []
                    for m in gr[group_letter]["matches"]:
                        rows.append({
                            "team_a": m["team_a"],
                            "score_a": m["score_a"],
                            "score_b": m["score_b"],
                            "team_b": m["team_b"],
                            "winner": m["team_a"] if m["winner"] == "home" else m["team_b"],
                        })
                    st.dataframe(pd.DataFrame(rows), use_container_width=True)


# ---------------------------------------------------------------------------
# Page 5 : Most Likely World Cup
# ---------------------------------------------------------------------------
with tabs[4]:
    st.header("Most Likely World Cup Timeline")
    if need_results():
        res = st.session_state.results
        if not res.get("sample_sim"):
            st.warning("Pas de sim echantillon disponible.")
        else:
            most, _ = build_scenarios(res, res["sample_sim"]["group_results"])
            st.markdown(f"### Champion le plus probable: **{most['champion']}**")
            st.caption("Reconstruit via argmax par slot sur l'ensemble des simulations.")
            # Bracket visualise via sankey-like
            mapping_df = get_mapping()
            st.subheader("Bracket (1 sim exemple du sample)")
            st.plotly_chart(bracket_sankey(res["sample_sim"]["bracket"]), use_container_width=True)
            st.subheader("Detail des matchs R32")
            rows = []
            for m in most["bracket"]["R32"]:
                rows.append({
                    "team_a": m["team_a"], "score_a": m["score_a"],
                    "score_b": m["score_b"], "team_b": m["team_b"],
                    "P(a)": f"{100*m['p_a']:.1f}%", "P(b)": f"{100*m['p_b']:.1f}%",
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True)


# ---------------------------------------------------------------------------
# Page 6 : Chaos World Cup
# ---------------------------------------------------------------------------
with tabs[5]:
    st.header("Chaos World Cup (Rare Scenario)")
    if need_results():
        res = st.session_state.results
        if not res.get("best_chaos_sim"):
            st.warning("Aucune sim avec entropie suffisante.")
        else:
            _, chaos = build_scenarios(res, res["sample_sim"]["group_results"])
            st.markdown(f"### Champion improbable: **{chaos['champion']}**")
            st.markdown(f"**Score d'entropie**: {res.get('chaos_score', 0):.2f}  |  "
                        f"**Upsets**: {len(chaos.get('upset_matches', []))}")
            st.subheader("Upsets detectes (gains avec < 30% de chance)")
            up = pd.DataFrame(chaos.get("upset_matches", []))
            if not up.empty:
                st.dataframe(up, use_container_width=True)
            st.subheader("Bracket chaos")
            st.plotly_chart(bracket_sankey(chaos["bracket"]), use_container_width=True)


# ---------------------------------------------------------------------------
# Page 7 : Downloads
# ---------------------------------------------------------------------------
with tabs[6]:
    st.header("🎬 Video Reel Generator")
    st.caption("Genere une video 9:16 (1080x1920) prete pour Instagram Reels / TikTok / YouTube Shorts")

    if not need_results():
        st.info("Lance d'abord une simulation dans la sidebar.")
    else:
        res = st.session_state.results
        mapping_df = get_mapping()
        from video.ui_integration import build_sim_for_video, render_video_to_bytes, make_thumbnail_from_sim

        # --- Configuration ---
        st.subheader("Configuration de la video")
        c1, c2, c3 = st.columns(3)
        with c1:
            video_mode = st.selectbox("Mode", ["most_likely", "variance"],
                                       index=0,
                                       help="most_likely = parcours le plus probable / variance = une sim reelle au hasard")
        with c2:
            if video_mode == "variance":
                video_variant = st.selectbox("Variant", ["random", "chaos", "median", "best"],
                                              index=1,
                                              help="chaos = sim la plus improbable / random = aleatoire / best = sim ou la track_team performe le mieux")
            else:
                video_variant = "random"
                st.text_input("Variant", value="N/A (most_likely)", disabled=True)
        with c3:
            target_duration = st.slider("Duree (s)", 10, 30, 20)

        c4, c5 = st.columns(2)
        with c4:
            video_fps = st.selectbox("FPS", [24, 30, 60], index=1)
        with c5:
            # Taille : depend de la duree et fps
            total_frames = int(target_duration * video_fps)
            st.metric("Frames a rendre", f"{total_frames}")

        st.info(f"Avec la simulation en cache ({res['n_sims']} sims), le rendu prend ~{total_frames * 0.4:.0f}s "
                f"(sans re-run de sim).")

        # --- Generation ---
        st.subheader("1. Generer la simulation pour la video")
        st.caption("Construit la sim (mode 2 ou 3) depuis les resultats en cache. Tres rapide (< 5s).")

        if st.button("Construire la sim video", type="secondary", use_container_width=True):
            with st.spinner("Construction de la sim..."):
                strengths = get_strengths(st.session_state.strengths)
                sim_video = build_sim_for_video(res, video_mode, video_variant, strengths,
                                                  league_avg=league_avg, seed=int(seed))
                st.session_state.sim_video = sim_video
                st.session_state.video_mode_used = video_mode
                st.session_state.video_variant_used = video_variant
                # Thumbnail
                thumb = make_thumbnail_from_sim(sim_video, mapping_df)
                thumb_path = os.path.join(ROOT, "outputs", "visuals", f"video_thumb_{video_mode}_{video_variant}.png")
                os.makedirs(os.path.dirname(thumb_path), exist_ok=True)
                thumb.save(thumb_path, "PNG")
                st.session_state.video_thumb_path = thumb_path
            st.success(f"Sim prete ! Champion: **{sim_video.get('champion', '?')}** "
                       f"| Runner-up: **{sim_video.get('runner_up', '?')}**")

        if "sim_video" in st.session_state and st.session_state.get("video_mode_used") == video_mode:
            sim_video = st.session_state.sim_video
            champ = sim_video.get("champion", "?")
            runner = sim_video.get("runner_up", "?")
            c_champ, c_run = st.columns(2)
            c_champ.metric("Champion de la sim", champ)
            c_run.metric("Finaliste", runner)
            if "video_thumb_path" in st.session_state:
                st.image(st.session_state.video_thumb_path, caption="Apercu (frame champion)",
                          use_container_width=True)

            # --- Generation video ---
            st.subheader("2. Generer la video MP4")
            st.caption(f"Rend {total_frames} frames puis exporte en MP4 (H.264, ~{total_frames * 0.4:.0f}s de calcul).")

            if st.button(f"🎬 Generer la video ({target_duration}s @ {video_fps}fps)",
                          type="primary", use_container_width=True):
                progress_bar = st.progress(0, text="Demarrage...")
                log_box = st.empty()
                logs = []

                def log_cb(msg):
                    logs.append(msg)
                    log_box.caption("  \n".join(logs[-5:]))

                def prog_cb(pct, msg):
                    progress_bar.progress(pct, text=msg)

                t0 = time.time()
                try:
                    video_bytes = render_video_to_bytes(
                        sim_video, mapping_df,
                        target_duration=target_duration,
                        fps=video_fps,
                        progress_callback=prog_cb,
                        log_callback=log_cb,
                    )
                    elapsed = time.time() - t0
                    st.session_state.video_bytes = video_bytes
                    st.session_state.video_filename = (
                        f"wc2026_{video_mode}_{video_variant}_{int(target_duration)}s.mp4"
                    )
                    st.success(f"Video generee en {elapsed:.0f}s ({len(video_bytes) / 1024 / 1024:.1f} MB)")
                except Exception as e:
                    st.error(f"Erreur generation: {e}")
                    import traceback
                    st.code(traceback.format_exc())

        # --- Download ---
        if "video_bytes" in st.session_state and st.session_state.video_bytes:
            st.subheader("3. Telecharger")
            st.video(st.session_state.video_bytes, format="video/mp4")
            st.download_button(
                label="⬇ Telecharger le MP4",
                data=st.session_state.video_bytes,
                file_name=st.session_state.video_filename,
                mime="video/mp4",
                type="primary",
                use_container_width=True,
            )
            size_mb = len(st.session_state.video_bytes) / 1024 / 1024
            st.caption(f"Taille : {size_mb:.1f} MB  |  Format : 9:16 (1080x1920)  |  "
                        f"Pret pour Instagram Reels, TikTok, YouTube Shorts")


# ---------------------------------------------------------------------------
# Page 8 : Downloads
# ---------------------------------------------------------------------------
with tabs[7]:
    st.header("Downloads")
    if not need_results():
        pass
    else:
        mapping_df = get_mapping()
        # Strengths (biased)
        if os.path.exists(STRENGTHS_BIASED_CSV):
            with open(STRENGTHS_BIASED_CSV, "rb") as f:
                st.download_button("⬇ team_strength_biased.csv", f,
                                   file_name="team_strength_biased.csv", mime="text/csv")
        if os.path.exists(STRENGTHS_CSV):
            with open(STRENGTHS_CSV, "rb") as f:
                st.download_button("⬇ team_strength_raw.csv", f,
                                   file_name="team_strength_raw.csv", mime="text/csv")
        # Champion / qualification
        for fn, label in [
            ("champion_distribution.csv", "⬇ champion_distribution.csv"),
            ("qualification_probs.csv", "⬇ qualification_probs.csv"),
            ("stage_reach_probs.csv", "⬇ stage_reach_probs.csv"),
            ("team_biases_applied.csv", "⬇ team_biases_applied.csv"),
            ("most_probable_scenario.json", "⬇ most_probable_scenario.json"),
            ("chaos_scenario.json", "⬇ chaos_scenario.json"),
        ]:
            p = os.path.join(OUT_CSV_DIR, fn)
            if os.path.exists(p):
                with open(p, "rb") as f:
                    st.download_button(label, f, file_name=fn,
                                       mime="text/csv" if fn.endswith(".csv") else "application/json")
        # Stories
        for fn in ["stories_summary.json", "crazy_matches.json"]:
            p = os.path.join(STORIES_DIR, fn)
            if os.path.exists(p):
                with open(p, "rb") as f:
                    st.download_button(f"⬇ {fn}", f, file_name=fn, mime="application/json")
        # Images
        st.subheader("Images Instagram")
        if os.path.isdir(ASSETS_DIR):
            for fn in sorted(os.listdir(ASSETS_DIR)):
                if fn.endswith(".png"):
                    with open(os.path.join(ASSETS_DIR, fn), "rb") as f:
                        st.download_button(f"⬇ {fn}", f, file_name=fn, mime="image/png")
            st.subheader("Apercu")
            cols = st.columns(3)
            i = 0
            for fn in sorted(os.listdir(ASSETS_DIR)):
                if fn.endswith(".png"):
                    with cols[i % 3]:
                        st.image(os.path.join(ASSETS_DIR, fn), use_container_width=True)
                    i += 1

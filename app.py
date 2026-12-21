"""UG-DSF test server — Streamlit UI.

    streamlit run app.py
    # LAN / teammates:
    streamlit run app.py --server.address 0.0.0.0 --server.port 8501

Tabs
  1. Predict           single image -> prediction, class probabilities, gate values, geometry
  1b. Live             live-ish camera: webcam / video / test images -> face crop -> model -> fps HUD
  2. Stress sweep      same image through the 6 test conditions (lighting + occlusion)
  3. Batch benchmark   run a checkpoint over 100 / 500 / all 3,068 test images and compare
                       with the stored seed-42 eval.json
  4. Side-by-side      the same image through every in-repo checkpoint (sequential, RAM-safe)
  5. Models            the model list (3-seed mean ± std) straight from models.json
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

st.set_page_config(page_title="UG-DSF · Facial Expression Test Server", page_icon="🙂",
                   layout="wide", initial_sidebar_state="expanded")

import streamlit.components.v1 as components  # noqa: E402
from streamlit_app import core, live, mjpeg, webrtc_live  # noqa: E402
import io as _io  # noqa: E402
import time as _time  # noqa: E402

CLASSES = core.registry()["class_names"]

# --- public / tunnel mode (all optional, local defaults unchanged) ------------
# LIVE_PORT=8765             fixed MJPEG port so a second tunnel can point at it
# LIVE_STREAM_BASE=https://  public base URL of that stream (default: http://127.0.0.1:<port>)
# LIVE_FPS=30                frame-rate cap of the live worker
# LIVE_DEFAULT_SOURCE="Test images (RAF-DB)"   preselect a source in the Live tab
import os as _os
import threading as _threading

LIVE_STREAM_BASE = _os.environ.get("LIVE_STREAM_BASE", "").rstrip("/")
LIVE_PORT = int(_os.environ.get("LIVE_PORT", "0") or 0)
LIVE_FPS = float(_os.environ.get("LIVE_FPS", "30") or 30)
LIVE_DEFAULT_SOURCE = _os.environ.get("LIVE_DEFAULT_SOURCE", "").strip()


@st.cache_resource
def _live_hub() -> dict:
    """One live worker per app process (shared by all browser sessions)."""
    return {"lock": _threading.Lock(), "worker": None, "server": None, "port": None}


def _stream_base(port: int) -> str:
    return LIVE_STREAM_BASE or f"http://127.0.0.1:{port}"


def pct(v: float | None, nd: int = 2) -> str:
    return "—" if v is None else f"{v * 100:.{nd}f}"


def ms(d: dict | None, key: str, nd: int = 2) -> str:
    """mean ± std as a percent string."""
    if not d:
        return "—"
    v = d.get(key)
    if not v:
        return "—"
    s = f"{v['mean'] * 100:.{nd}f}"
    if v.get("std") is not None and v.get("n", 0) > 1:
        s += f" ± {v['std'] * 100:.{nd}f}"
    return s


# =========================================================================== sidebar
models = core.models_with_bundle()
ids = [m["id"] for m in models]
order = {m["id"]: i for i, m in enumerate(models)}
labels = {m["id"]: f"{m['id']} · {m['name']}" for m in models}

with st.sidebar:
    st.title("UG-DSF")
    st.caption("Facial expression recognition · test server")
    _auto = core.auto_device()
    _default_id = "E1" if _auto.get("kind", "") == "cpu" and "E1" in ids else "E5"
    prev_id = st.session_state.get("model_id", _default_id)
    mid = st.selectbox("Checkpoint", ids, index=order.get(prev_id, order.get(_default_id, 0)),
                       format_func=lambda i: labels[i])
    st.session_state["model_id"] = mid
    meta = core.model_meta(mid)
    c = meta["metrics"]["clean"]
    st.caption(f"3-seed clean: **{ms(c, 'acc')}%** acc · **{ms(c, 'macro_f1')}%** Macro-F1  \n"
               f"ECE {ms(c, 'ece_pre')}% → {ms(c, 'ece_ts')}% after TS")
    st.caption(f"Params {meta['params_m']['mean']:.2f} M · "
               f"bundle `{meta['bundle']['path']}` ({meta['bundle']['bytes'] / 1e6:.1f} MB, "
               f"{meta['bundle']['format']})")

    st.divider()
    _profs = core.device_profiles()
    _opts = ["auto"] + [p["key"] for p in _profs]

    def _dev_label(k: str) -> str:
        if k == "auto":
            return f"Auto → {_auto['label']}"
        p = next(x for x in _profs if x["key"] == k)
        return p["label"] + ("" if p["kind"] in ("discrete", "cpu") else f" · {p['kind']}")

    _prev_dev = st.session_state.get("device_key", "auto")
    if _prev_dev not in _opts:
        _prev_dev = "auto"
    if len(_profs) == 1 and _profs[0].get("kind") == "cpu":
        # CPU-only host (e.g. Streamlit Community Cloud): a one-entry "Compute" dropdown looks
        # broken, so state the resolved device as a caption and always use "auto".
        device = "auto"
        st.caption(f"Compute: {_auto['label']} — this public demo host has no GPU; "
                   f"CPU-only (fastest cross-platform checkpoint preselected: E1).")
    else:
        device = st.selectbox("Compute", _opts, index=_opts.index(_prev_dev),
                              format_func=_dev_label,
                              help="Auto: CUDA/ROCm GPU → discrete DirectML GPU → integrated "
                                   "DirectML GPU (iGPU) → CPU.")
    st.session_state["device_key"] = device
    dev_label = _auto["label"] if device == "auto" else _dev_label(device)
    if _auto.get("kind") == "cpu":
        st.caption("CPU-only deployment: the fastest checkpoint (E1 · ResNet-18, RGB-only, ~24 ms/img on 8 threads vs ~53 ms for E5) is preselected.")

    st.divider()
    st.caption("Checkpoint = one seed-42 export from `weights/`. "
               "Other seeds live on GitHub Releases.")

bundle = core.get_bundle(mid)

# ============================================================================== live
def _live_html(port: int) -> str:
    base = _stream_base(port)
    return f"""<!doctype html><html><body style="margin:0;background:transparent;font-family:system-ui,sans-serif">
<img id="v" src="{base}/stream" style="width:100%;max-width:560px;border-radius:10px;display:block;background:#111"/>
<div id="s" style="font-size:13px;color:#9aa0a6;padding:6px 2px 0">connecting…</div>
<div id="h" style="font-size:13px;color:#e8a33d;padding:2px 0 0"></div>
<script>
const BASE = '{base}';
async function tick() {{
  try {{
    const r = await fetch(BASE + '/stats');
    const j = await r.json();
    const S = document.getElementById('s'), H = document.getElementById('h');
    if (j.status === 'ok') {{
      S.textContent = `${{j.label}} · ${{(j.confidence * 100).toFixed(1)}}%   |   fps ${{j.fps.toFixed(1)}} · ${{j.ms.toFixed(0)}} ms   |   w_geo ${{j.w_geo.toFixed(3)}} · face ${{j.m > 0.05 ? 'yes' : 'no'}} (c ${{j.c.toFixed(2)}}) · s_rgb ${{j.s_rgb.toFixed(2)}} · s_geo ${{j.s_geo.toFixed(2)}}`;
      H.textContent = '';
    }} else {{
      S.textContent = j.status + ' · fps ' + j.fps.toFixed(1) + ' · ' + j.ms.toFixed(0) + ' ms';
      H.textContent = j.hint || '';
    }}
  }} catch (e) {{ /* server closed or tunnel down */ }}
}}
setInterval(tick, 250); tick();
</script></body></html>"""


# ============================================================================= header
st.header("Facial expression recognition — test server")
st.caption("Pick a checkpoint in the sidebar, give it a face, and see the prediction, the "
           "per-class probabilities, and (for gated models) how much it trusted the geometry stream.")

img = st.session_state.get("img")
img_src = st.session_state.get("img_src", "")
img_true = st.session_state.get("img_true")

tab_predict, tab_live, tab_stress, tab_batch, tab_side, tab_models = st.tabs(
    ["🔍 Predict", "📷 Live", "🌗 Stress sweep", "📊 Batch benchmark", "⚖️ Side-by-side",
     "📋 Models"])

# ============================================================================ 1. PREDICT
with tab_predict:
    left, right = st.columns([1, 1.9], gap="large")
    with left:
        up = st.file_uploader("Upload a face image", type=["jpg", "jpeg", "png", "webp"])
        if up is not None:
            rgb = core.read_rgb(up.getvalue())
            st.session_state["img"] = rgb
            st.session_state["img_src"] = up.name
            st.session_state["img_true"] = None
            img, img_src, img_true = rgb, up.name, None

        if core.dataset_ready():
            if st.button("🎲 Random test face", width="stretch"):
                df = core.test_table()
                rng = np.random.default_rng()
                got = core.load_test_image(int(rng.integers(0, len(df))))
                if got is not None:
                    st.session_state["img"], st.session_state["img_true"], st.session_state["img_src"] = got
                    st.session_state["img_src"] = f"test #{got[1]} · {got[2]}"
                    img = got[0]
                    img_src = st.session_state["img_src"]
                    img_true = got[1]
            if st.button("♻️ Clear", width="stretch"):
                for k in ("img", "img_src", "img_true"):
                    st.session_state.pop(k, None)
                img, img_src, img_true = None, "", None
            if core.dataset_source() == "bundled":
                st.caption("RAF-DB test sample (3,068 images) is bundled with this demo.")
        else:
            st.caption("RAF-DB images not found locally — upload a photo above.")

        cond = st.selectbox("Condition applied to the image", core.CONDITIONS,
                            format_func=core.COND_LABELS.get)
        if img is not None:
            st.image(img)
            st.caption(f"Source: {img_src}" + (f" · label {CLASSES[img_true]}" if img_true is not None else ""))

    with right:
        if img is None:
            st.info("Upload a face photo or pick a random RAF-DB test image to start.")
        else:
            with st.spinner("Running…"):
                out = core.predict(bundle, img, condition=cond, device=device)
            if getattr(bundle, "device_note", None):
                st.warning(f"⚠️ {bundle.device_note}")

            ok = "" if img_true is None else (" ✅ correct" if out["pred"] == img_true else
                                              f" ❌ true: {CLASSES[img_true]}")
            st.subheader(f"{out['label']}  ·  {out['confidence']:.1%}{ok}")
            mrow = st.columns(3)
            mrow[0].metric("Confidence", f"{out['confidence']:.1%}")
            if bundle.uses_geo:
                mrow[1].metric("w_geo", f"{out.get('w_geo', 0):.3f}")
                mrow[2].metric("face detected", "yes" if out["m"] > 0.5 else "no")
            else:
                mrow[1].metric("stream", "RGB only")
                mrow[2].metric("params", f"{bundle.num_params() / 1e6:.1f} M")

            probs = pd.DataFrame({"class": bundle.class_names, "probability": out["probs"]})
            st.bar_chart(probs.set_index("class"), height=260)

            if bundle.uses_geo:
                st.caption(f"detector confidence c = **{out['c']:.2f}** · "
                           f"s_rgb = **{out.get('s_rgb', float('nan')):.2f}** · "
                           f"s_geo = **{out.get('s_geo', float('nan')):.2f}** · "
                           f"temperature T = **{out['temperature']:.2f}**")

            with st.expander("Model internals (raw logits, calibration)"):
                st.caption(f"Temperature T = {out['temperature']:.3f} is applied to the softmax; "
                           f"argmax and accuracy are unchanged by T.")
                lt = pd.DataFrame({"class": bundle.class_names,
                                   "logit": np.round(out["logits"], 3),
                                   "prob (calibrated)": np.round(out["probs"], 4),
                                   "prob (raw)": np.round(out["probs_raw"], 4)})
                st.dataframe(lt, hide_index=True, width="content")

            if bundle.uses_geo and "mp" in out:
                mp = out["mp"]
                with st.expander("Geometry inspector (MediaPipe features fed to the model)"):
                    from src.mp_features import BLENDSHAPE_NAMES, GEO_NAMES
                    bs = pd.Series(mp["blendshapes"], index=BLENDSHAPE_NAMES).sort_values(ascending=False)
                    st.caption("Top 12 blendshape scores (active facial-action units):")
                    st.bar_chart(pd.DataFrame({"score": bs.head(12)}), height=240)
                    ratios = pd.DataFrame({"ratio (raw)": np.round(mp["geo"], 4),
                                           "ratio (scaled)": np.round(out["geo_vector"][52:], 3)},
                                          index=GEO_NAMES)
                    st.dataframe(ratios, width="content")

# ============================================================================== LIVE
with tab_live:
    st.caption("Live camera: every frame goes BlazeFace face crop → MediaPipe geometry → model → "
               "calibrated softmax → annotated JPEG, on the compute device selected in the sidebar. "
               "A two-thread worker (CPU prep || GPU inference) serves smooth MJPEG; press **Stop** to end it.")
    _hub = _live_hub()
    _cams = core.camera_list()
    # Cloud mode: no server camera (Linux / headless) and no RAF-DB images on disk.
    _cloud = (not _cams) and (not core.dataset_ready())
    if _cloud:
        st.caption("This deployment has no server camera and no RAF-DB test images — live mode "
                   "uses the **viewer's browser camera** when `streamlit-webrtc` is installed, "
                   f"processed on **{dev_label}**.")
        c1, c2, c3 = st.columns([1.4, 1, 1])
        cond_live = c1.selectbox("Condition (applied live)", core.CONDITIONS, index=0,
                                 format_func=core.COND_LABELS.get, key="live_cond")
        crop_on = c2.toggle("Auto crop", value=True, key="live_crop",
                            help="BlazeFace box → square crop (30% margin) → 100×100. Needed for "
                                 "webcam frames; RAF-DB images are already aligned.")
        smooth_on = c3.toggle("Smooth", value=True, key="live_smooth",
                              help="EMA on class probabilities (0.65 old / 0.35 new) so the readout "
                                   "does not flicker frame to frame.")
        if webrtc_live.available():
            st.info("Browser-camera live mode sends frames from **your** browser to this server "
                    "over WebRTC. Streamlit Community Cloud's proxy blocks WebRTC UDP, so a live "
                    "stream only connects through a TURN relay — add the `CLOUDFLARE_TURN_KEY_ID` "
                    "and `CLOUDFLARE_TURN_KEY_API_TOKEN` secrets to this app. Without them the "
                    "streamer hangs at “Connection is taking longer than expected”. The **Predict** "
                    "tab (upload a photo) works without a TURN relay.")
            _webrtc_on = st.checkbox("Enable browser camera (WebRTC)", value=False,
                                     key="cloud_webrtc_on",
                                     help="Off by default: only start the WebRTC streamer once the "
                                          "TURN secrets are configured.")
            if _webrtc_on:
                st.caption("Allow camera access in your browser when prompted. Frames are processed "
                           f"on **{dev_label}**; audio is not used.")
                try:
                    import streamlit_webrtc as _sw
                    _bun = core.get_bundle(mid)
                    _sw.webrtc_streamer(
                        key="cloud_live",
                        **webrtc_live.streamer_kwargs(
                            _bun, core.get_extractor() if _bun.uses_geo else None,
                            core.device_for(device), dev_label, cond_live, crop_on, smooth_on))
                except Exception as e:  # noqa: BLE001
                    st.error(f"Browser-camera live mode failed: {e}")
        else:
            st.info("This server has no camera and no RAF-DB images. Use the Predict tab to "
                    "upload a face photo, or add streamlit-webrtc to requirements for "
                    "browser-camera live mode.")
    elif not _cams and core.dataset_ready():
        # Camera-less host with the test sample (e.g. Streamlit Community Cloud): the local
        # MJPEG worker is unreachable through Cloud's proxy, so pre-compute annotated frames
        # and play them in-page (client-side HTML/JS, no WebRTC or extra port needed).
        st.caption("This host has no camera. The reel plays pre-computed RAF-DB test images "
                   "(the bundled 3,068-image sample) client-side in your browser — no WebRTC "
                   "needed.")
        c1, c2, c3 = st.columns([1.4, 1, 1])
        cond_live = c1.selectbox("Condition (applied live)", core.CONDITIONS, index=0,
                                 format_func=core.COND_LABELS.get, key="live_cond")
        n_frames = c2.selectbox("Frames", [12, 20, 30], index=1, key="live_reel_n")
        if c3.button("▶️ Play test-image reel", key="live_reel_go", type="primary"):
            from streamlit_app import reel
            with st.spinner(f"Rendering {n_frames} frames…"):
                _html, _frames = reel.build_reel(bundle, condition=cond_live, device=device,
                                                 n=n_frames)
            st.session_state["live_reel"] = {
                "html": _html, "frames": _frames, "mid": mid, "cond": cond_live,
                "n": len(_frames), "src": core.dataset_source(),
            }
        _saved = st.session_state.get("live_reel")
        if _saved:
            if _saved.get("mid") != mid or _saved.get("cond") != cond_live:
                st.info("Selection changed — press **▶️ Play test-image reel** to render a "
                        "reel for this checkpoint / condition.")
            else:
                from streamlit_app import reel
                components.html(_saved["html"], height=reel.reel_height(340))
                _frames = _saved["frames"]
                _n = len(_frames)
                _n_ok = sum(1 for f in _frames if f.get("pred") == f.get("true_label"))
                st.caption(f"{_n} images from the bundled RAF-DB test sample · cycling at the "
                           f"in-frame speed selector · {_n_ok}/{_n} correct")
                with st.expander("Frames"):
                    _rows = [{k: v for k, v in f.items() if k != "image"} for f in _frames]
                    st.dataframe(pd.DataFrame(_rows), hide_index=True)
        else:
            st.info("Press **▶️ Play test-image reel** to render a short annotated reel of "
                    "RAF-DB test images right here in the page.")
    else:
        src_opts = list(_cams) + (["Test images (RAF-DB)"] if core.dataset_ready() else [])
        if not src_opts:
            src_opts = ["(no camera found)"]
        _prev_src = st.session_state.get("live_src_name")
        if _prev_src not in src_opts and LIVE_DEFAULT_SOURCE in src_opts:
            _prev_src = LIVE_DEFAULT_SOURCE
        _src_idx = src_opts.index(_prev_src) if _prev_src in src_opts else 0
        _csrc, _cref = st.columns([6, 1])
        src_name = _csrc.selectbox("Camera / source", src_opts, index=_src_idx, key="live_src_sel",
                                   help="Windows camera devices by name — virtual cameras (Camo Studio, OBS, "
                                        "phone link) appear here too. 'Test images (RAF-DB)' runs without a camera.")
        if _cref.button("↻", key="live_rescan", help="Rescan cameras (start Camo Studio first, then rescan)"):
            core.camera_list.clear()
            st.rerun()
        c1, c2, c3 = st.columns([1.4, 1, 1])
        cond_live = c1.selectbox("Condition (applied live)", core.CONDITIONS, index=0,
                                 format_func=core.COND_LABELS.get, key="live_cond")
        crop_on = c2.toggle("Auto crop", value=True, key="live_crop",
                            help="BlazeFace box → square crop (30% margin) → 100×100. Needed for webcam "
                                 "frames; RAF-DB images are already aligned.")
        smooth_on = c3.toggle("Smooth", value=True, key="live_smooth",
                              help="EMA on class probabilities (0.65 old / 0.35 new) so the readout "
                                   "does not flicker frame to frame.")

        _w = _hub.get("worker")
        _alive = bool(_w is not None and _w.running)

        def _live_stop() -> None:
            with _hub["lock"]:
                _hw, _hs = _hub.get("worker"), _hub.get("server")
                if _hw is not None:
                    _hw.stop()
                if _hs is not None:
                    _hs.stop()
                _hub.update(worker=None, server=None, port=None)

        b1, b2 = st.columns([1, 2.4])
        if not _alive:
            if b1.button("▶️ Start live", key="live_start", type="primary"):
                _is_cam = src_name in _cams
                try:
                    if _is_cam:
                        _src = live.FrameSource("cam", _cams.index(src_name), name=src_name)
                    else:
                        df = core.test_table()
                        rng = np.random.default_rng(7)
                        pick = rng.choice(len(df), size=min(64, len(df)), replace=False)
                        _src = live.FrameSource("images", images=[df.iloc[int(i)]["path"] for i in pick])
                    if not _src.is_open:
                        raise RuntimeError("device did not open (camera busy or missing)")
                    _bun = core.get_bundle(mid)
                    with _hub["lock"]:
                        _ow, _os = _hub.get("worker"), _hub.get("server")
                        if _ow is not None:
                            _ow.stop()
                        if _os is not None:
                            _os.stop()
                        _wnew, _srv = mjpeg.launch(
                            _bun, _src, core.get_extractor() if _bun.uses_geo else None,
                            core.device_for(device), dev_label, condition=cond_live,
                            crop=crop_on, smooth=smooth_on, fps_limit=LIVE_FPS,
                            port=LIVE_PORT, idle_timeout=(0 if LIVE_STREAM_BASE else 90))
                        _hub.update(worker=_wnew, server=_srv, port=_srv.port)
                    st.session_state["live_src_name"] = src_name
                except Exception as e:  # noqa: BLE001
                    st.error(f"Could not start {src_name}: {e}")
                st.rerun()
        else:
            if b1.button("⏹ Stop", key="live_stop"):
                _live_stop()
                st.rerun()

        if _alive:
            _port = int(_hub["port"])
            _w = _hub["worker"]
            st.caption(f"Streaming **{_w.src.describe()}** · condition **{core.COND_LABELS.get(cond_live, cond_live)}** "
                       f"· **{dev_label}** · {_stream_base(_port)}")
            components.html(_live_html(_port), height=520)
            st.markdown(f"[Open the raw stream in a new tab]({_stream_base(_port)}/stream) · "
                        f"[stats JSON]({_stream_base(_port)}/stats)")
        else:
            _hint = ("No camera device was found — start Camo Studio (or plug a webcam), press ↻ and pick it. "
                     if not _cams else "")
            st.info(_hint + "Pick a source, then press **▶️ Start live**. "
                    "A phone webcam (Camo Studio) shows up as its own device in the list — press ↻ after starting it.")

# ============================================================================ 2. STRESS
with tab_stress:
    if img is None:
        st.info("Load an image in the **Predict** tab first.")
    else:
        st.caption(f"One image · {labels[mid]} → all six evaluation conditions "
                   f"(clean, over-exposed, dark, very dark, eyes occluded, mouth occluded).")
        run = st.button("Run all 6 conditions", type="primary")
        if run:
            from src.stress import apply_condition
            rows, outs = [], {}
            with st.spinner("Running 6 conditions…"):
                for cd in core.CONDITIONS:
                    o = core.predict(bundle, img, condition=cd, device=device)
                    outs[cd] = o
                    rows.append({
                        "condition": core.COND_LABELS[cd],
                        "prediction": o["label"],
                        "confidence": o["confidence"],
                        "w_geo": o.get("w_geo"),
                        "m": o["m"],
                        "c": o["c"],
                    })
            st.session_state["stress_rows"] = rows
            st.session_state["stress_key"] = (mid, img_src, cond)

        if st.session_state.get("stress_rows") is not None:
            cols = st.columns(6)
            for col, cd in zip(cols, core.CONDITIONS):
                from src.stress import apply_condition
                col.image(apply_condition(img, cd), caption=core.COND_LABELS[cd], width="stretch")
            dfr = pd.DataFrame(rows if run else st.session_state["stress_rows"])
            if bundle.uses_geo:
                dfr["w_geo"] = dfr["w_geo"].map(lambda v: None if v is None else round(float(v), 3))
            st.dataframe(dfr, hide_index=True, width="content")

# =========================================================================== 3. BATCH
with tab_batch:
    if not core.dataset_ready():
        # Dataset-less host: stop here so no batch controls render at all.
        st.info("Batch benchmark runs the checkpoint over the 3,068 RAF-DB test images, which are "
                "not bundled in this public demo. Upload a photo in Predict, or run the app "
                "locally with the dataset.")
    else:
        c1, c2, c3 = st.columns([1.2, 1, 1])
        cond_b = c1.selectbox("Condition", core.CONDITIONS, format_func=core.COND_LABELS.get,
                              key="batch_cond")
        n_choice = c2.selectbox("Images", ["100", "500", "All 3,068"], index=0, key="batch_n")
        n = 0 if n_choice.startswith("All") else int(n_choice)
        c3.caption("Runs this checkpoint (seed 42) and compares with the stored seed-42 `eval.json`.")
        if st.button("Run benchmark", type="primary"):
            bar = st.progress(0.0, text="starting…")

            def _cb(frac: float) -> None:
                bar.progress(min(1.0, float(frac)), text=f"inference {frac * 100:.0f}%")

            res = core.run_batch(bundle, cond_b, n, device=device, progress=_cb)
            bar.empty()
            st.session_state["batch_res"] = res
            st.session_state["batch_meta"] = {"model": mid, "cond": cond_b, "n": res["n"]}

        res = st.session_state.get("batch_res")
        if res:
            bm = st.session_state.get("batch_meta", {})
            st.caption(f"model {bm.get('model')} · {core.COND_LABELS.get(bm.get('cond'), '')} · "
                       f"{res['n']:,} images · {res['sec']:.1f} s on {res['device']}")

            stored = core.stored_eval(bundle)
            sc = (stored or {}).get("test", {}).get(bm.get("cond", ""), {})
            rows = [
                ("Accuracy (%)", res["acc"] * 100, (sc.get("uncal") or {}).get("acc", None)),
                ("Macro-F1 (%)", res["macro_f1"] * 100, (sc.get("uncal") or {}).get("macro_f1", None)),
                ("ECE pre-TS (%)", res["ece_pre"] * 100, (sc.get("uncal") or {}).get("ece", None)),
                ("ECE post-TS (%)", res["ece_ts"] * 100, (sc.get("cal") or {}).get("ece", None)),
                ("NLL pre-TS", res["nll_pre"], (sc.get("uncal") or {}).get("nll", None)),
                ("Brier pre-TS", res["brier_pre"], (sc.get("uncal") or {}).get("brier", None)),
            ]
            tbl = pd.DataFrame(
                [(name, round(v, 4), None if ref is None else round(ref * 100, 2) if "%" in name else round(ref, 4))
                 for name, v, ref in rows],
                columns=["metric", "measured", "stored (full split)"])
            st.dataframe(tbl, hide_index=True, width="content")

            cm = np.asarray(res["confusion"], dtype=float)
            cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
            st.caption("Row-normalised confusion matrix (rows = true class, columns = predicted):")
            cdf = pd.DataFrame(np.round(cmn, 2), index=CLASSES, columns=CLASSES)
            st.dataframe(cdf, width="content")

            if res.get("mean_w_geo") is not None:
                st.caption(f"mean w_geo over the batch: {res['mean_w_geo']:.3f}")

            if res["n"] < 3068:
                st.caption("Sample of the test split — numbers will differ slightly from the full-split "
                           "reference in the right column.")

# =========================================================================== 4. SIDE
with tab_side:
    if img is None:
        st.info("Load an image in the **Predict** tab first.")
    else:
        st.caption("Runs every in-repo checkpoint on this image, **one at a time** and frees it "
                   "before the next (safe on 1 GB RAM).")
        if st.button("Compare all checkpoints", type="primary"):
            rows = []
            prog = st.progress(0.0, text="models…")
            for i, m in enumerate(models):
                prog.progress((i + 1) / len(models), text=f"{m['id']} …")
                b = core.get_bundle(m["id"])
                o = core.predict(b, img, condition=cond, device=device)
                rows.append({
                    "model": m["id"], "name": m["name"], "prediction": o["label"],
                    "confidence": round(float(o["confidence"]), 3),
                    "w_geo": None if not b.uses_geo else round(float(o.get("w_geo", 0.0)), 3),
                    "agrees with E5": None,
                })
                del b, o
                core.clear_bundle_cache()  # free the fp32 weights before loading the next model
            prog.empty()
            e5 = next((r["prediction"] for r in rows if r["model"] == "E5"), None)
            for r in rows:
                if e5 is not None:
                    r["agrees with E5"] = (r["prediction"] == e5)
            st.session_state["side_rows"] = rows

        rows = st.session_state.get("side_rows")
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="content")
            labels_only = [r["prediction"] for r in rows]
            top = max(set(labels_only), key=labels_only.count)
            st.caption(f"Consensus of {len(rows)} checkpoints: **{top}** "
                       f"({labels_only.count(top)}/{len(rows)}) · condition {core.COND_LABELS[cond]}")

# ========================================================================== 5. MODELS
with tab_models:
    reg = core.registry()
    rows = []
    for m in reg["models"]:
        c = m["metrics"]["clean"]
        rows.append({
            "ID": m["id"], "Model": m["name"], "Seeds": m["n_seeds"],
            "Params (M)": round(m["params_m"]["mean"], 2),
            "Acc (%)": ms(c, "acc"), "Macro-F1 (%)": ms(c, "macro_f1"),
            "ECE pre (%)": ms(c, "ece_pre"), "ECE TS (%)": ms(c, "ece_ts"),
            "Checkpoint": ("weights/" + Path(m["bundle"]["path"]).name + f" ({m['bundle']['bytes'] / 1e6:.1f} MB)")
                          if m.get("bundle") else "GitHub Release",
        })
    st.subheader("Clean test performance (RAF-DB, 3,068 images)")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="content")
    st.caption("3-seed mean ± std (seeds 42/43/44; E1b is seed 42 only). "
               "ECE columns are %; TS = post-hoc temperature scaling fitted on the validation split.")

    st.subheader("Stress Macro-F1 (%)")
    srows = []
    for m in reg["models"]:
        st_ = m["metrics"]["stress_macro_f1"]
        r = {"ID": m["id"]}
        for cd in core.CONDITIONS:
            r[core.COND_LABELS[cd]] = ms(st_, cd)
        srows.append(r)
    st.dataframe(pd.DataFrame(srows), hide_index=True, width="content")

    st.caption(f"{reg['counts']['published_models']} published models · "
               f"{reg['counts']['in_repo_bundles']} in-repo bundles · "
               f"{reg['counts']['release_checkpoints']} extra-seed checkpoints on GitHub Releases · "
               f"{reg['counts']['legacy_runs']} superseded runs hidden.")

st.divider()
st.caption("Local test server · 7-class RAF-DB facial expression recognition · "
           "checkpoints are fp16 exports, dequantised to fp32 on load.")

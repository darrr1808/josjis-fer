"""Self-contained 'rolling reel' HTML builder for camera-less Streamlit Cloud hosts.

Instead of the local MJPEG server (which needs its own port + iframe and cannot work behind
Streamlit Community Cloud's proxy), this pre-computes ``n`` annotated RAF-DB test frames
(core.predict + live.annotate), JPEG-encodes them as data URIs and emits ONE inline HTML
snippet (inline CSS + tiny vanilla JS) that loops client-side with play/pause and a
6/12/24 fps selector.  Render it with ``st.components.v1.html(html, height=reel_height(width))``.

Only stdlib is imported at module top so the module imports cheaply (e.g. under AppTest).
numpy / PIL / torch / streamlit_app.core are imported at call time.
"""
from __future__ import annotations

import base64
import io
import json
from typing import Any

# Hard ceiling for the snippet returned to the browser (bytes, UTF-8).
MAX_HTML_BYTES = 600_000
SPEEDS = (6, 12, 24)


def reel_height(width: int = 340) -> int:
    """Component height (px) to pass to ``st.components.v1.html(html, height=...)``."""
    return int(width) + 90


def _class_names(bundle) -> list[str] | None:
    names = getattr(bundle, "class_names", None)
    if names:
        return [str(x) for x in names]
    cfg = getattr(bundle, "cfg", None) or {}
    names = (cfg.get("data") or {}).get("class_names")
    if names:
        return [str(x) for x in names]
    return None


def _predict(bundle, rgb, condition: str, device: str, extractor=None) -> dict:
    """core.predict unless the caller supplied an explicit geo extractor."""
    from streamlit_app import core

    if extractor is not None and getattr(bundle, "uses_geo", False):
        return bundle.predict_image(rgb, extractor=extractor, condition=condition,
                                    device=core.device_for(device))
    return core.predict(bundle, rgb, condition=condition, device=device)


def _encode(im, quality: int) -> str:
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=int(quality), optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _html_shell(payload: list[dict[str, Any]], width: int, fps: int) -> str:
    """One self-contained snippet: inline CSS, inline data URIs, vanilla JS."""
    fps = int(fps) if int(fps) in SPEEDS else min(SPEEDS, key=lambda s: abs(s - int(fps)))
    options = "".join(
        f'<option value="{s}"{" selected" if s == fps else ""}>{s} fps</option>'
        for s in SPEEDS
    )
    data = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    w = int(width)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<style>
html,body{{margin:0;padding:0;background:#ffffff;color:#1f2933;
  font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;}}
.reel{{width:{w}px;max-width:100%;margin:0 auto;box-sizing:border-box;padding:8px;
  border:1px solid #e2e8f0;border-radius:10px;background:#ffffff;}}
.reel img{{display:block;width:100%;height:auto;border-radius:6px;background:#f1f5f9;}}
.readout{{margin:6px 2px 0;font-size:12px;line-height:16px;height:16px;
  white-space:nowrap;overflow:hidden;text-overflow:ellipsis;font-variant-numeric:tabular-nums;}}
.readout .ok{{color:#137333;font-weight:600;}}
.readout .bad{{color:#b3261e;font-weight:600;}}
.ctl{{display:flex;align-items:center;gap:8px;margin-top:6px;font-size:12px;line-height:24px;}}
.ctl button,.ctl select{{font:inherit;font-size:12px;height:24px;padding:0 8px;color:#1f2933;
  background:#f8fafc;border:1px solid #cbd2d9;border-radius:6px;cursor:pointer;}}
.ctl button{{min-width:56px;}}
.ctl .count{{margin-left:auto;color:#52606d;font-variant-numeric:tabular-nums;}}
</style></head>
<body>
<div class="reel">
  <img id="fr" alt="rolling demo frame">
  <div class="readout" id="ro"></div>
  <div class="ctl">
    <button id="pp" type="button">Pause</button>
    <select id="sp" aria-label="speed">{options}</select>
    <span class="count" id="ct">1/{len(payload)}</span>
  </div>
</div>
<script>
(function(){{
  var FR={data};
  var img=document.getElementById('fr'),ro=document.getElementById('ro'),
      ct=document.getElementById('ct'),pp=document.getElementById('pp'),sp=document.getElementById('sp');
  var i=0,playing=true,hz={fps},timer=null;
  for(var k=0;k<FR.length;k++){{var pre=new Image();pre.src=FR[k].s;}}
  function add(txt){{ro.appendChild(document.createTextNode(txt));}}
  function show(n){{
    var f=FR[n];img.src=f.s;
    ro.textContent='';
    add('true: '+f.t+' \\u00b7 ');
    var pe=document.createElement('span');
    pe.textContent='pred: '+f.p;pe.className=(f.p===f.t)?'ok':'bad';ro.appendChild(pe);
    add(' \\u00b7 conf '+Math.round(f.c*100)+'%');
    if(f.w!==null&&f.w!==undefined){{add(' \\u00b7 w_geo '+Number(f.w).toFixed(2));}}
    ct.textContent=(n+1)+'/'+FR.length;
  }}
  function stop(){{if(timer){{clearInterval(timer);timer=null;}}}}
  function start(){{stop();timer=setInterval(function(){{i=(i+1)%FR.length;show(i);}},1000/hz);}}
  pp.addEventListener('click',function(){{
    playing=!playing;pp.textContent=playing?'Pause':'Play';
    if(playing){{start();}}else{{stop();}}
  }});
  sp.addEventListener('change',function(){{hz=Number(sp.value);if(playing){{start();}}}});
  show(0);if(FR.length>1){{start();}}
}})();
</script>
</body></html>"""


def _payload(frames: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{
        "s": f["image"],
        "t": f["true_label"],
        "p": f["pred"],
        "c": round(float(f["confidence"]), 4),
        "w": None if f.get("w_geo") is None else round(float(f["w_geo"]), 3),
    } for f in frames]


def build_reel(bundle, condition: str = "clean", device: str = "cpu", n: int = 20, seed: int = 7,
               fps: int = 12, width: int = 340, jpeg_q: int = 70, extractor=None
               ) -> tuple[str, list[dict]]:
    """Pre-compute an annotated rolling reel -> (self-contained html, frames).

    Picks ``n`` distinct random RAF-DB test images (seeded), runs ``core.predict`` with the
    requested condition, annotates with ``live.annotate``, resizes to ``width`` px and
    JPEG-encodes each frame as a data URI.  The snippet is always < 600 KB: if needed the
    JPEG quality is lowered, then trailing frames are dropped (returned ``frames`` matches
    the snippet).
    """
    import numpy as np
    from PIL import Image
    from streamlit_app import core, live

    df = core.test_table()
    if df is None:
        raise RuntimeError("RAF-DB test set not found on this machine")
    total = len(df)
    if total == 0:
        raise ValueError("test table is empty")
    n = max(1, int(n))
    width = max(64, int(width))

    rng = np.random.default_rng(seed)
    order = rng.permutation(total)
    names = _class_names(bundle)

    imgs: list[Image.Image] = []
    metas: list[dict[str, Any]] = []
    for idx in order:
        if len(metas) >= n:
            break
        item = core.load_test_image(int(idx))
        if item is None:
            continue
        rgb, y, _name = item
        out = _predict(bundle, rgb, condition=condition, device=device, extractor=extractor)
        arr = live.annotate(rgb, out)            # returns RGB uint8
        im = Image.fromarray(arr).convert("RGB")
        w, h = im.size
        if w != width:
            nh = max(1, int(round(h * width / float(w))))
            lanczos = getattr(getattr(Image, "Resampling", Image), "LANCZOS")
            im = im.resize((width, nh), lanczos)
        if names and 0 <= int(y) < len(names):
            true_label: Any = names[int(y)]
        else:
            true_label = int(y)
        w_geo = float(out["w_geo"]) if (out.get("uses_geo") and "w_geo" in out
                                        and out["w_geo"] is not None) else None
        metas.append({
            "idx": int(idx),
            "image": "",
            "true_label": true_label,
            "pred": str(out["label"]),
            "confidence": float(out["confidence"]),
            "m": None if out.get("m") is None else float(out["m"]),
            "c": None if out.get("c") is None else float(out["c"]),
            "w_geo": w_geo,
        })
        imgs.append(im)

    if not metas:
        raise RuntimeError("no readable test images found for the reel")

    # Encode under the size ceiling: drop JPEG quality, then trailing frames if needed.
    q = max(10, int(jpeg_q))
    keep = len(metas)
    html = ""
    frames: list[dict] = []
    while True:
        frames = [dict(m, image=_encode(im, q)) for m, im in zip(metas[:keep], imgs[:keep])]
        html = _html_shell(_payload(frames), width, fps)
        size = len(html.encode("utf-8"))
        if size < MAX_HTML_BYTES:
            break
        if q > 35:
            q = max(35, int(q * 0.75))
            continue
        if keep <= 1:
            raise ValueError(f"reel exceeds {MAX_HTML_BYTES} bytes even with one frame")
        keep = max(1, int(keep * 0.85))
    assert len(html.encode("utf-8")) < MAX_HTML_BYTES
    return html, frames

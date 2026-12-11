"""Write a self-contained HTML page for reviewing sign and signal assets.

Run from the repository root::

    .venv/bin/python -m tools.asset_review [--out debug/asset_review.html] [--count 10]

Every asset is a card with its picture, an id, its key parameters and a
feedback box.  "Copy all feedback" collects the filled-in boxes as
``id: feedback`` lines.
"""

from __future__ import annotations

import argparse
import base64
import html
import io
from pathlib import Path

from PIL import Image

from src.sim.signs import build as signs
from src.sim.signs import signals

SECTIONS = (
    ("Stop signs", ("stop",)),
    ("Yield / regulatory", ("regulatory",)),
    ("Warning signs", ("warning",)),
    ("Guide signs", ("guide",)),
    ("Speed limit", ("speed_limit",)),
)
SPEEDS = ("25", "35", "45", "55", "65", "15", "30", "40", "50", "70", "20", "60")
THUMB_PX = 230

CSS = """
body{font:14px/1.4 system-ui,-apple-system,"Segoe UI",sans-serif;margin:0;padding:16px 20px 60px;background:#f6f7f8;color:#1c1e21}
h1{font-size:22px;margin:0 0 4px} h2{font-size:18px;margin:32px 0 4px;border-bottom:1px solid #d5d8dc;padding-bottom:4px}
h3{font-size:14px;margin:18px 0 8px;font-family:ui-monospace,Menlo,Consolas,monospace;color:#444}
.top{background:#fff;border:1px solid #d5d8dc;border-radius:8px;padding:12px 14px;max-width:900px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(210px,1fr));gap:12px}
.grid.wide{grid-template-columns:repeat(auto-fill,minmax(330px,1fr))}
.card{background:#fff;border:1px solid #d5d8dc;border-radius:8px;padding:8px;display:flex;flex-direction:column;gap:6px}
.pic{background:#8fa6bd;border-radius:6px;display:flex;justify-content:center;align-items:center;gap:6px;padding:8px;min-height:120px}
.pic img{max-width:100%;height:auto;display:block}
.pic.trio img{max-width:31%}
.id{font-family:ui-monospace,Menlo,Consolas,monospace;font-size:12px;font-weight:600;word-break:break-all}
.meta{font-size:12px;color:#555}
textarea{width:100%;box-sizing:border-box;font:inherit;border:1px solid #c3c7cc;border-radius:6px;padding:5px 6px;resize:vertical}
.card textarea{height:44px} .card.filled{border-color:#2f7d4f;box-shadow:0 0 0 1px #2f7d4f}
button{font:inherit;padding:7px 14px;border:1px solid #2456a6;background:#2f6fd0;color:#fff;border-radius:6px;cursor:pointer}
#status{margin-left:10px;color:#2f7d4f} #out{display:none;margin-top:10px;height:160px;font-family:ui-monospace,Menlo,Consolas,monospace;font-size:12px}
"""

JS = """
function collect(){
  var lines=[],g=document.getElementById('general').value.trim();
  if(g){lines.push('general: '+g.replace(/\\s*\\n\\s*/g,' / '));}
  document.querySelectorAll('textarea[data-id]').forEach(function(t){
    var v=t.value.trim();
    if(v){lines.push(t.getAttribute('data-id')+': '+v.replace(/\\s*\\n\\s*/g,' / '));}
  });
  return lines.join('\\n');
}
function showFallback(text,msg){
  var out=document.getElementById('out');
  out.style.display='block';out.value=text;out.focus();out.select();
  var ok=false;try{ok=document.execCommand('copy');}catch(e){}
  document.getElementById('status').textContent=ok?'Copied.':msg;
}
function copyAll(){
  var text=collect(),status=document.getElementById('status');
  if(!text){status.textContent='No feedback entered yet.';return;}
  if(navigator.clipboard&&navigator.clipboard.writeText){
    navigator.clipboard.writeText(text).then(function(){
      status.textContent='Copied '+text.split('\\n').length+' line(s).';
      var out=document.getElementById('out');out.style.display='block';out.value=text;
    },function(){showFallback(text,'Clipboard unavailable: copy the text below.');});
  }else{showFallback(text,'Clipboard unavailable: copy the text below.');}
}
document.addEventListener('input',function(e){
  var t=e.target;
  if(t.matches&&t.matches('textarea[data-id]')){t.closest('.card').classList.toggle('filled',t.value.trim()!=='');}
});
"""


def _data_uri(img: Image.Image, max_px: int = THUMB_PX) -> str:
    if max(img.size) > max_px:
        img = img.copy()
        img.thumbnail((max_px, max_px), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _card(asset_id: str, meta: str, images, trio: bool = False) -> str:
    pics = "".join(f'<img alt="{html.escape(asset_id)}" src="{_data_uri(im)}">' for im in images)
    safe = html.escape(asset_id, quote=True)
    return (
        f'<div class="card"><div class="pic{" trio" if trio else ""}">{pics}</div>'
        f'<div class="id">{safe}</div><div class="meta">{html.escape(meta)}</div>'
        f'<textarea data-id="{safe}" placeholder="feedback"></textarea></div>'
    )


def sign_cards(kind: str, count: int):
    """Cards for one sign kind: a factory-new one, seeded ones, a vandalised one."""
    count = max(2, int(count))
    cards = []
    for i in range(count):
        seed = i
        wear = 0.0 if i == 0 else (1.0 if i == count - 1 else None)
        text = SPEEDS[i % len(SPEEDS)] if kind == "speed_limit" else None
        img = signs.generate_sign(kind, seed=seed, text=text, wear=wear)
        level = signs.sign_wear(kind, seed) if wear is None else wear
        width, height = signs.sign_size_m(kind, seed)
        asset_id = f"{kind}#seed={seed}"
        if wear is not None:
            asset_id += f",wear={wear:g}"
        shown = text if text is not None else signs.sign_text(kind, seed)
        meta = f"wear {level:.2f} | {width:.2f} x {height:.2f} m | centre {signs.sign_mount_height_m(kind, seed):.2f} m"
        if shown and kind in ("speed_limit", "street_name", "route_marker", "exit"):
            meta += f' | text "{shown}"'
        cards.append(_card(asset_id, meta, [img]))
    return cards


def signal_cards(count: int):
    """Cards for seeded signal heads, each shown red, yellow and green."""
    cards = []
    for seed in range(max(1, int(count))):
        spec = signals.random_signal_spec(seed)
        size = (300, 170) if spec.orientation == "horizontal" else (150, 300)
        images = [signals.render_signal_preview(spec, state, size=size) for state in ("red", "yellow", "green")]
        lamps = "+".join(name.replace("_arrow_", "-arrow-") for name in spec.lamps[3:])
        meta = (
            f"{spec.orientation} | {len(spec.lamps)} lamps{' (' + lamps + ')' if lamps else ''} | "
            f"{int(spec.lamp_diameter_m * 100)} cm | {spec.visor} visor | {spec.mount} at {spec.mount_height_m:.1f} m | "
            f"backplate {'with border' if spec.backplate_border else ('yes' if spec.backplate else 'no')} | wear {spec.wear:.2f}"
        )
        cards.append(_card(f"signal#seed={seed}", meta, images, trio=True))
    return cards


def build_page(count: int = 10, signal_count: int = 16, kinds=None) -> str:
    """Return the review page as an HTML string.

    *count* is the number of seeds per sign kind, *signal_count* the number of
    signal specs, and *kinds* optionally limits which sign kinds are shown.
    """
    wanted = tuple(signs.SIGN_KINDS if kinds is None else kinds)
    parts = [
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width, initial-scale=1'>",
        f"<title>Sign and signal asset review</title><style>{CSS}</style></head><body>",
        "<h1>Sign and signal asset review</h1>",
        "<div class='top'><p>Type feedback under any asset, then copy it all. "
        "Each kind starts with a factory-new sign and ends with a vandalised one.</p>",
        "<textarea id='general' placeholder='General notes' style='height:70px'></textarea>",
        "<p><button type='button' onclick='copyAll()'>Copy all feedback</button><span id='status'></span></p>",
        "<textarea id='out' readonly></textarea></div>",
    ]
    for title, categories in SECTIONS:
        section_kinds = [k for k in wanted if signs.sign_category(k) in categories]
        if not section_kinds:
            continue
        parts.append(f"<h2>{html.escape(title)}</h2>")
        for kind in section_kinds:
            parts.append(f"<h3>{html.escape(kind)}</h3><div class='grid'>{''.join(sign_cards(kind, count))}</div>")
    if signal_count > 0:
        parts.append("<h2>Traffic signals</h2>")
        parts.append(f"<div class='grid wide'>{''.join(signal_cards(signal_count))}</div>")
    parts.append(f"<script>{JS}</script></body></html>")
    return "".join(parts)


def write_page(path="debug/asset_review.html", count: int = 10, signal_count: int = 16, kinds=None) -> Path:
    """Write the review page to *path* and return the path."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(build_page(count=count, signal_count=signal_count, kinds=kinds), encoding="utf-8")
    return out


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", default="debug/asset_review.html")
    parser.add_argument("--count", type=int, default=10, help="seeds per sign kind")
    parser.add_argument("--signals", type=int, default=16, help="number of signal specs")
    args = parser.parse_args(argv)
    out = write_page(args.out, count=args.count, signal_count=args.signals)
    print(f"Wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()

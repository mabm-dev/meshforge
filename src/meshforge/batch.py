"""Procesamiento por lotes con cache SHA256 y galeria HTML de resultados QA."""

from __future__ import annotations

import hashlib
import html
import json
from pathlib import Path

from meshforge.pipeline import refine_asset
from meshforge.remote_runner import RemoteTowerConfig

SUPPORTED_EXTS = {".glb", ".gltf", ".fbx", ".obj"}


def compute_cache_key(file_path: Path, preset_name: str, target_faces: int | None, texture_size: int | None, delight: float) -> str:
    h = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    h.update(f"|{preset_name}|{target_faces}|{texture_size}|{delight:.2f}".encode("utf-8"))
    return h.hexdigest()[:16]


def render_batch_gallery_html(results: list[dict], out_path: Path) -> Path:
    """Genera una galeria HTML autocontenida con todos los assets procesados y su nota QA."""
    cards = []
    for item in results:
        stem = html.escape(item.get("stem", "asset"))
        status = item.get("status", "error")
        qa = item.get("qa", {})
        grade = html.escape(str(qa.get("grade", "-")))
        score = qa.get("score", "-")
        hp = item.get("highpoly", {}).get("tris", 0)
        lp = item.get("lowpoly", {}).get("tris", 0)
        red = item.get("reduction_pct", 0)
        fs = item.get("file_size", {})
        in_mb = fs.get("input_mb", 0)
        out_mb = fs.get("output_glb_mb", 0)
        preview_rel = ""
        if item.get("exports", {}).get("preview_png"):
            try:
                preview_rel = str(Path(item["exports"]["preview_png"]).relative_to(out_path.parent)).replace("\\", "/")
            except ValueError:
                preview_rel = ""
        sheet_rel = ""
        if item.get("textures", {}).get("contact_sheet"):
            try:
                sheet_rel = str(Path(item["textures"]["contact_sheet"]).relative_to(out_path.parent)).replace("\\", "/")
            except ValueError:
                sheet_rel = ""
        warnings = qa.get("warnings") or []
        warn_html = "".join(f"<li>{html.escape(w)}</li>" for w in warnings) if warnings else "<li class='ok'>Sin alertas QA</li>"
        img_tag = f"<img src='{html.escape(preview_rel)}' alt='{stem}'>" if preview_rel else "<div class='noimg'>Sin preview</div>"
        sheet_link = f" · <a href='{html.escape(sheet_rel)}'>Contact Sheet PBR</a>" if sheet_rel else ""

        cards.append(
            f"""<article class="card">
  {img_tag}
  <div class="body">
    <div class="head"><strong>{stem}</strong><span class="badge grade-{grade}">{grade} · {score}/100</span></div>
    <div class="meta">{hp:,} → <b>{lp:,}</b> tris (−{red}%) · {in_mb} MB → <b>{out_mb} MB</b> ({html.escape(status)}){sheet_link}</div>
    <ul>{warn_html}</ul>
  </div>
</article>"""
        )

    doc = f"""<!doctype html>
<html lang="es"><head><meta charset="utf-8"><title>MeshForge — Informe de Lote</title>
<style>
  body {{ margin:0; padding:24px; background:#14171d; color:#eceef2; font:14px system-ui,sans-serif; }}
  h1 {{ margin:0 0 18px; font-size:20px; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(360px,1fr)); gap:16px; }}
  .card {{ background:#1f242e; border:1px solid #2f3646; border-radius:10px; overflow:hidden; }}
  .card img {{ width:100%; display:block; background:#0d1016; }}
  .noimg {{ height:180px; display:grid; place-items:center; color:#778; background:#0d1016; }}
  .body {{ padding:12px 14px; }}
  .head {{ display:flex; justify-content:space-between; align-items:center; margin-bottom:6px; }}
  .meta {{ color:#9aa3b2; font-size:13px; margin-bottom:8px; }}
  .meta a {{ color:#e6a83a; }}
  .badge {{ padding:2px 8px; border-radius:999px; font-weight:700; font-size:12px; background:#2e3545; }}
  .grade-S, .grade-A {{ background:#14532d; color:#86efac; }}
  .grade-B {{ background:#713f12; color:#fde047; }}
  .grade-C, .grade-F {{ background:#7f1d1d; color:#fca5a5; }}
  ul {{ margin:0; padding-left:18px; color:#facc15; font-size:12px; }}
  ul li.ok {{ color:#4ade80; }}
</style></head><body>
<h1>MeshForge — Resumen de Lote ({len(results)} assets)</h1>
<div class="grid">{''.join(cards)}</div>
</body></html>"""

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(doc, encoding="utf-8")
    return out_path


def run_batch(
    input_dir: str | Path,
    output_dir: str | Path,
    preset_name: str = "unity_architecture",
    runner: str = "ssh",
    target_faces: int | None = None,
    texture_size: int | None = None,
    delight_strength: float = 0.0,
    remote_config: RemoteTowerConfig | None = None,
    use_cache: bool = True,
) -> dict:
    in_root = Path(input_dir).resolve()
    out_root = Path(output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    files = sorted(p for p in in_root.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS)
    results: list[dict] = []

    for fpath in files:
        asset_out = out_root / fpath.stem
        cache_file = asset_out / ".meshforge_cache.json"
        key = compute_cache_key(fpath, preset_name, target_faces, texture_size, delight_strength)

        if use_cache and cache_file.exists():
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            if cached.get("cache_key") == key and Path(cached.get("report_path", "")).exists():
                rep = json.loads(Path(cached["report_path"]).read_text(encoding="utf-8"))
                rep["stem"] = fpath.stem
                rep["cached"] = True
                results.append(rep)
                continue

        rep = refine_asset(
            input_path=fpath,
            output_dir=asset_out,
            preset_name=preset_name,
            runner=runner,
            target_faces=target_faces,
            texture_size=texture_size,
            delight_strength=delight_strength,
            remote_config=remote_config,
        )
        rep["stem"] = fpath.stem
        rep["cached"] = False
        cache_file.write_text(json.dumps({"cache_key": key, "report_path": rep["report_path"]}, indent=2), encoding="utf-8")
        results.append(rep)

    gallery = render_batch_gallery_html(results, out_root / "batch_report.html")
    summary = {
        "status": "ok",
        "total_assets": len(results),
        "gallery_html": str(gallery),
        "assets": [{"stem": r["stem"], "score": r.get("qa", {}).get("score"), "grade": r.get("qa", {}).get("grade"), "cached": r.get("cached", False)} for r in results],
    }
    (out_root / "batch_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary

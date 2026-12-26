"""Build the hosted (read-only) site into hosted/public.

    .venv/bin/python scripts/export_site.py      then:  cd hosted && vercel deploy

Ships the web app plus slimmed match data. No video files, pose keypoints, local
paths or training features: video plays from YouTube's embedded player.
"""
import gzip
import json
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "hosted" / "public"
# only matches listed here are published
YOUTUBE = {"usa_bul_2026": "Z7u7G6x9al8", "pol_fin_2026": "-dlBSZrl7kE", "jpn_can_2026": "KXTM8uPRA5I"}


def put_gz(path: Path, obj) -> None:
    """Gzipped JSON, unpacked in the browser (keeps the upload small)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(json.dumps(obj, separators=(",", ":")).encode(), 9, mtime=0))


def export(mid: str, d: Path) -> dict:
    m = json.loads((d / "match.json").read_text())
    info = m["match"]
    info["video_path"], info["youtube_id"] = "", YOUTUBE[mid]
    for r in m["rallies"]:
        r["clip_path"] = None
        for e in r["events"]:
            e.pop("features", None)
    out = OUT / "data" / mid
    out.mkdir(parents=True)
    (out / "match.json").write_text(json.dumps(m, separators=(",", ":")))
    put_gz(out / "ball.bin", json.loads((d / "ball.json").read_text()))
    for c in sorted((d / "tracks").glob("chunk_*.json")):
        frames = json.loads(c.read_text())["frames"]
        put_gz(out / "tracks" / f"{c.stem}.bin", {"frames": {f: [row[:10] for row in rows] for f, rows in frames.items()}})
    return {"id": mid, "title": info["title"], "event": info["event"], "teams": info["teams"],
            "duration_s": info["frame_count"] / info["fps"], "rallies": len(m["rallies"]),
            "source_kind": info["source_kind"], "views": len(m["views"]),
            "needs_review": any(v.get("needs_review") for v in m["views"])}


def main() -> None:
    shutil.rmtree(OUT, ignore_errors=True)
    subprocess.run(["npm", "run", "build", "--", "--outDir", str(OUT), "--emptyOutDir"], cwd=ROOT / "frontend",
                   env={**os.environ, "VITE_HOSTED": "1"}, check=True)
    listing = []
    for mid in YOUTUBE:
        d = ROOT / "data" / "matches" / mid
        job = d / "job.json"
        if not (d / "match.json").is_file() or (job.is_file() and json.loads(job.read_text())["state"] != "done"):
            print(f"skip {mid}: not analyzed yet")
            continue
        listing.append(export(mid, d))
        print(f"exported {mid}")
    (OUT / "data" / "matches.json").write_text(json.dumps(listing))
    leaks = [p for p in OUT.rglob("*") if p.is_file()
             and str(Path.home()).encode() in (gzip.decompress(p.read_bytes()) if p.suffix == ".bin" else p.read_bytes())]
    if leaks:
        raise SystemExit(f"local paths found in {leaks[:5]}")
    print(f"{sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file()) / 1e6:.1f} MB in {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

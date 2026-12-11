#!/usr/bin/env python3
"""02_fps_census.py —— 帧率/分辨率/时长普查（CPU 即可，不花 GPU 钱）

用法:
  python3 02_fps_census.py --cremad $ROOT/data/CREMA-D --ravdess $ROOT/data/RAVDESS/AV --out $ROOT/work
产出:
  frame_rate_census.csv   每个视频一行
  frame_rate_summary.txt  帧率分布、时长统计、读取失败清单
"""
import argparse, json, os, subprocess
from multiprocessing import Pool
from pathlib import Path
import pandas as pd

def probe(path):
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0",
           "-show_entries", "stream=codec_name,width,height,r_frame_rate,avg_frame_rate,nb_frames:format=duration",
           "-of", "json", str(path)]
    try:
        out = json.loads(subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout or "{}")
        st = (out.get("streams") or [{}])[0]
        def frac(s):
            try:
                a, b = s.split("/"); return round(float(a) / float(b), 3) if float(b) else None
            except Exception:
                return None
        return dict(path=str(path), codec=st.get("codec_name"), width=st.get("width"), height=st.get("height"),
                    r_fps=frac(st.get("r_frame_rate", "")), avg_fps=frac(st.get("avg_frame_rate", "")),
                    nb_frames=st.get("nb_frames"), duration=float(out.get("format", {}).get("duration", "nan")),
                    ok=bool(st))
    except Exception as e:
        return dict(path=str(path), ok=False, err=str(e))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cremad"); ap.add_argument("--ravdess"); ap.add_argument("--out", default=".")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    jobs = []
    if a.cremad:
        jobs += [("CREMA-D", p) for p in sorted(Path(a.cremad, "VideoFlash").glob("*.flv"))]
    if a.ravdess:
        jobs += [("RAVDESS", p) for p in sorted(Path(a.ravdess).rglob("01-01-*.mp4"))]  # 音视频+语音
    print(f"共 {len(jobs)} 个视频，{a.workers} 进程")
    with Pool(a.workers) as pool:
        rows = pool.map(probe, [p for _, p in jobs], chunksize=16)
    df = pd.DataFrame(rows); df.insert(0, "dataset", [d for d, _ in jobs])
    Path(a.out).mkdir(parents=True, exist_ok=True)
    df.to_csv(Path(a.out, "frame_rate_census.csv"), index=False)
    lines = []
    for ds, g in df.groupby("dataset"):
        lines += [f"== {ds}: {len(g)} 个，读取失败 {int((~g.ok).sum())} 个",
                  "avg_fps 分布:\n" + g.avg_fps.round(2).value_counts().head(10).to_string(),
                  "r_fps 分布:\n" + g.r_fps.round(2).value_counts().head(10).to_string(),
                  "分辨率:\n" + (g.width.astype(str) + "x" + g.height.astype(str)).value_counts().head(5).to_string(),
                  "时长(秒):\n" + g.duration.describe().round(2).to_string(),
                  "失败清单:\n" + "\n".join(g.loc[~g.ok, "path"].head(30))]
    Path(a.out, "frame_rate_summary.txt").write_text("\n\n".join(lines), encoding="utf-8")
    print("\n\n".join(lines))

if __name__ == "__main__":
    main()

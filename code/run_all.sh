#!/usr/bin/env bash
# run_all.sh —— 一条命令跑完全流程（可断点续跑：已完成的步骤自动跳过）
# 用法（务必在 tmux 里）：
#   tmux new -s run
#   bash /root/prep/run_all.sh            （默认 ROOT=/root/aver）
# 任一步失败会停下并给出对应日志；修好后重跑同一条命令即可从断点继续。
set -uo pipefail
ROOT=${ROOT:-/root/aver}
P=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$ROOT"/{work,feats,results,logs}
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}

step() {
  local name=$1; shift
  if [ -f "$ROOT/logs/$name.done" ]; then echo "[跳过] $name 已完成"; return 0; fi
  echo "===== [$name] 开始 $(date '+%F %T')"
  "$@" 2>&1 | tee "$ROOT/logs/$name.log"
  local rc=${PIPESTATUS[0]}
  if [ "$rc" -ne 0 ]; then
    echo "!!!!! [$name] 失败 (rc=$rc)。日志见 $ROOT/logs/$name.log；修好后重跑本命令会从这里继续。"
    exit "$rc"
  fi
  touch "$ROOT/logs/$name.done"; echo "===== [$name] 完成 $(date '+%F %T')"
}

check_data() {
  local n1 n2
  n1=$(find "$ROOT"/data/CREMA-D/VideoFlash -name '*.flv' -size +2k 2>/dev/null | wc -l)
  n2=$(find "$ROOT"/data/RAVDESS/AV -name '01-01-*.mp4' 2>/dev/null | wc -l)
  echo "CREMA-D flv=$n1 (应 7442)  RAVDESS 音视频语音 mp4=$n2 (应 1440)"
  [ "$n1" -ge 7400 ] && [ "$n2" -ge 1380 ]
}

tools() {
  local miss=""
  for t in ffmpeg ffprobe git git-lfs wget unzip; do command -v $t >/dev/null || miss="$miss $t"; done
  if [ -n "$miss" ]; then
    echo "缺少:$miss → 尝试 apt 安装"
    apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq ffmpeg git git-lfs wget unzip tmux aria2 || true
  fi
  for t in ffmpeg ffprobe git git-lfs wget unzip; do command -v $t >/dev/null || { echo "仍缺少 $t"; return 1; }; done
  df -h "$ROOT" | tail -1
}

# ---- 阶段 A：环境（几分钟）----
step 00_tools     tools
step 00_env       bash "$P/00_check_env.sh"
step 00_pip       pip install -q pandas scipy scikit-learn transformers huggingface_hub
step 06_selftest  python3 "$P/06_fusion_lab.py" --selftest

# ---- 阶段 B：数据（1–4 小时，主要是下载）----
step 01_download  env ROOT="$ROOT" bash "$P/01_download.sh"
step 01_check     check_data
step 03_human     python3 "$P/03_human_reliance.py" --cremad "$ROOT/data/CREMA-D" --out "$ROOT/work"
step 02_fps       python3 "$P/02_fps_census.py" --cremad "$ROOT/data/CREMA-D" --ravdess "$ROOT/data/RAVDESS/AV" --out "$ROOT/work"
step 04_splits    python3 "$P/04_make_splits.py" --cremad "$ROOT/data/CREMA-D" --ravdess "$ROOT/data/RAVDESS/AV" --out "$ROOT/work"

# ---- 阶段 C：抽特征（先冒烟 4 条，再全量；视频约 2–3 小时）----
V="--repo $ROOT/code/vjepa-for-fer --ckpt $ROOT/weights/vith16-384.pth.tar"
A="--wavlm $ROOT/weights/wavlm-large"
step 05_smoke_v   python3 "$P/05_extract_feats.py" --modality video --dataset CREMA-D --work "$ROOT/work" --out "$ROOT/feats" $V --limit 4
step 05_smoke_a   python3 "$P/05_extract_feats.py" --modality audio --dataset CREMA-D --work "$ROOT/work" --out "$ROOT/feats" $A --limit 4
for DS in CREMA-D RAVDESS; do
  step "05_audio_$DS" python3 "$P/05_extract_feats.py" --modality audio --dataset "$DS" --work "$ROOT/work" --out "$ROOT/feats" $A
  step "05_video_$DS" python3 "$P/05_extract_feats.py" --modality video --dataset "$DS" --work "$ROOT/work" --out "$ROOT/feats" $V
done

# ---- 阶段 D：全部模型（3 种子 × 5 折）+ 分析报告 ----
step 06_main      python3 "$P/06_fusion_lab.py" --feats-dir "$ROOT/feats" --work "$ROOT/work" --dataset CREMA-D \
                    --human "$ROOT/work/human_reliance_cremad.csv" --cross RAVDESS --seeds 0 1 2 --out "$ROOT/results/cremad"
step 07_analyze   python3 "$P/07_analyze.py" --preds "$ROOT/results/cremad/preds.csv" --human "$ROOT/work/human_reliance_cremad.csv" \
                    --diag "$ROOT/results/cremad/diag_ushuffle.csv" --out "$ROOT/results/cremad"

# ---- 打包：把这个文件下载到 E:\新开论文\results\ 即可 ----
tar czf "$ROOT/results_bundle.tgz" -C "$ROOT" logs work/human_reliance_report.txt work/frame_rate_summary.txt \
    results/cremad/report.txt results/cremad/run_log.txt results/cremad/table_main_CREMA-D.csv \
    results/cremad/table_align.csv results/cremad/table_compl.csv results/cremad/table_tests.csv 2>/dev/null
echo "全部完成：$ROOT/results_bundle.tgz （含 D0/D1/D2 自动判定，见 results/cremad/report.txt）"

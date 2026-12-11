#!/usr/bin/env bash
# run_g4.sh —— D0 未过后的预案执行（2026-12-01 04:45 KST）：重抽保留 4×4 空间网格的视频特征，重跑 06/07
# 原因：v1 视频特征把每个时间点的 24×24 空间 token 全局平均，丢失人脸细节 → UV UAR 0.698 < 0.76
# v2：每段 8 个时间 tubelet 每 4 个合并、空间保留 4×4 → 每视频 8 段×2×16 = 256 token × 1280（音频特征不变，复用）
set -uo pipefail
ROOT=${ROOT:-/root/aver}; P=/root/prep
F=$ROOT/feats_g4; OUT=$ROOT/results/cremad_g4
mkdir -p "$F" "$OUT" "$ROOT/logs"
ln -sf "$ROOT/feats/CREMA-D_audio.npz" "$F/CREMA-D_audio.npz"
ln -sf "$ROOT/feats/RAVDESS_audio.npz" "$F/RAVDESS_audio.npz"

step() {
  local name=$1; shift
  if [ -f "$ROOT/logs/$name.done" ]; then echo "[跳过] $name"; return 0; fi
  echo "===== [$name] 开始 $(date '+%F %T')"
  "$@" 2>&1 | tee "$ROOT/logs/$name.log"; local rc=${PIPESTATUS[0]}
  [ "$rc" -ne 0 ] && { echo "!!!!! [$name] 失败 rc=$rc"; exit "$rc"; }
  touch "$ROOT/logs/$name.done"; echo "===== [$name] 完成 $(date '+%F %T')"
}

V="--repo $ROOT/code/vjepa-for-fer --ckpt $ROOT/weights/vith16-384.pth.tar --grid 4 --tpool 4"
step g4_smoke    python3 $P/05_extract_feats.py --modality video --dataset CREMA-D --work $ROOT/work --out $F $V --limit 4
step g4_v_CREMA  python3 $P/05_extract_feats.py --modality video --dataset CREMA-D --work $ROOT/work --out $F $V
step g4_v_RAV    python3 $P/05_extract_feats.py --modality video --dataset RAVDESS --work $ROOT/work --out $F $V
step g4_06       python3 $P/06_fusion_lab.py --feats-dir $F --work $ROOT/work --dataset CREMA-D \
                   --human $ROOT/work/human_reliance_cremad.csv --cross RAVDESS --seeds 0 1 2 --out $OUT
step g4_07       python3 $P/07_analyze.py --preds $OUT/preds.csv --human $ROOT/work/human_reliance_cremad.csv \
                   --diag $OUT/diag_ushuffle.csv --out $OUT
echo "G4 全部完成：$OUT/report.txt"

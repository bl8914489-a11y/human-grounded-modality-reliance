#!/usr/bin/env bash
# 01_download.sh —— 并行下载数据、预训练权重、基线代码（全部公开直下，零申请）
# 四路并行：CREMA-D(git-lfs 批量并发) | RAVDESS(6 路并发) | V-JEPA 权重(aria2 多线程) | WavLM + 代码
# 可只跑某一段: bash 01_download.sh cremad | ravdess | weights | code ；不带参数 = 全部并行
set -u
ROOT=${ROOT:-$HOME/aver}
mkdir -p "$ROOT"/{data,weights,code,work,logs}
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
STEP=${1:-all}

fetch() {  # fetch URL OUT：有 aria2c 用 16 线程，否则 wget 断点续传
  if command -v aria2c >/dev/null; then
    aria2c -c -x 16 -s 16 -k 4M --file-allocation=none --summary-interval=60 -d "$(dirname "$2")" -o "$(basename "$2")" "$1"
  else
    wget -c -q -O "$2" "$1"
  fi
}

dl_cremad() {
  echo ">>> CREMA-D（git-lfs 批量并发；跳过重复的 AudioMP3）"
  git lfs install
  cd "$ROOT/data"
  if [ ! -d CREMA-D/.git ]; then
    GIT_LFS_SKIP_SMUDGE=1 git clone https://gitlab.com/cs-cooper-lab/crema-d-mirror.git CREMA-D \
      || GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/CheyneyComputerScience/CREMA-D.git CREMA-D
  fi
  cd CREMA-D
  GIT_LFS_SKIP_SMUDGE=1 git checkout -f HEAD >/dev/null 2>&1 || true   # 修复被中断的检出
  git config lfs.concurrenttransfers 16
  for i in 1 2 3; do git lfs pull --exclude="AudioMP3/**" && break; echo "lfs pull 重试 $i"; sleep 10; done
  echo "CREMA-D flv 数: $(ls VideoFlash/*.flv 2>/dev/null | wc -l)（应为 7442）；非指针 flv: $(find VideoFlash -name '*.flv' -size +2k | wc -l)"
}

dl_ravdess() {
  echo ">>> RAVDESS 24 个 Video_Speech 包（约 13.4 GB，6 路并发），只解压音视频文件(01-开头)"
  mkdir -p "$ROOT/data/RAVDESS/zips" "$ROOT/data/RAVDESS/AV"
  cd "$ROOT/data/RAVDESS/zips"
  seq -w 1 24 | xargs -P 6 -I{} wget -c -q -O Video_Speech_Actor_{}.zip \
    "https://zenodo.org/records/1188976/files/Video_Speech_Actor_{}.zip?download=1"
  for z in Video_Speech_Actor_*.zip; do unzip -n -q "$z" '*/01-*' -d "$ROOT/data/RAVDESS/AV" || echo "解压失败 $z"; done
  echo "RAVDESS AV mp4 数: $(find "$ROOT/data/RAVDESS/AV" -name '01-*.mp4' | wc -l)（应为 1440）"
}

dl_weights() {
  echo ">>> V-JEPA ViT-H/16-384（9.7 GB）"
  fetch https://dl.fbaipublicfiles.com/jepa/vith16-384/vith16-384.pth.tar "$ROOT/weights/vith16-384.pth.tar"
  ls -la "$ROOT/weights/vith16-384.pth.tar"
  if [ "${EXTRA:-0}" = 1 ]; then fetch https://dl.fbaipublicfiles.com/jepa/vitl16/vitl16.pth.tar "$ROOT/weights/vitl16.pth.tar"; fi
}

dl_code() {
  echo ">>> WavLM-Large + 基线代码"
  cd "$ROOT/weights"
  python3 -c "from huggingface_hub import snapshot_download; snapshot_download('microsoft/wavlm-large', local_dir='wavlm-large')"
  cd "$ROOT/code"
  [ -d vjepa-for-fer ] || git clone https://github.com/lennarteingunia/vjepa-for-fer.git
  [ -d AVTCA ] || git clone https://github.com/shravan-18/AVTCA.git
}

case $STEP in
  cremad) dl_cremad ;; ravdess) dl_ravdess ;; weights) dl_weights ;; code) dl_code ;;
  all)
    dl_cremad  > "$ROOT/logs/dl_cremad.log"  2>&1 &
    dl_ravdess > "$ROOT/logs/dl_ravdess.log" 2>&1 &
    dl_weights > "$ROOT/logs/dl_weights.log" 2>&1 &
    dl_code    > "$ROOT/logs/dl_code.log"    2>&1 &
    wait
    tail -n 3 "$ROOT"/logs/dl_*.log ;;
esac
echo ">>> 完成。磁盘占用："; du -sh "$ROOT"/data/* "$ROOT"/weights/* 2>/dev/null

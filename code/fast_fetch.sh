#!/usr/bin/env bash
# fast_fetch.sh —— 下载加速补丁（2026-12-01 01:20 夜间实测后替换 01_download 的慢路径）
#  CREMA-D : GitLab LFS ≈0.3 MB/s → 改为对仍是 LFS 指针的文件从 GitHub 官方 media 地址 32 路并发直取（跳过 AudioMP3）
#  RAVDESS : Zenodo ≈0.1 MB/s → 23 个 Video_Speech 包走 HF 镜像 HoangPhuc7679/RAVDESS（逐个核对与 Zenodo 官方字节数一致），
#            HF 缺的 Actor_22 仍从 Zenodo 官方用 aria2 多线程取
#  权重/代码: aria2 断点续传 V-JEPA；WavLM 与基线代码幂等补齐
set -u
ROOT=${ROOT:-/root/aver}
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
LOG=$ROOT/logs; mkdir -p "$LOG"

cremad() {
  cd "$ROOT/data/CREMA-D" || return 1
  find . -path ./.git -prune -o -path ./AudioMP3 -prune -o -type f -size -400c -print \
    | while read -r f; do head -c 40 "$f" | grep -q git-lfs && echo "${f#./}"; done > /tmp/cremad_todo.txt
  echo "CREMA-D 待补文件: $(wc -l < /tmp/cremad_todo.txt)"
  xargs -a /tmp/cremad_todo.txt -P 32 -I{} sh -c \
    'curl -sfL --retry 6 --retry-delay 3 -m 300 -o "{}.part" "https://media.githubusercontent.com/media/CheyneyComputerScience/CREMA-D/master/{}" && mv "{}.part" "{}" || echo "FAIL {}"'
  left=$(find VideoFlash AudioWAV -type f -size -400c | wc -l)
  echo "CREMA-D 仍为指针的文件: $left ；flv 实体数: $(find VideoFlash -name '*.flv' -size +2k | wc -l)"
}

ravdess() {
  cd "$ROOT/data/RAVDESS/zips" || return 1
  rm -f Video_Speech_Actor_*.zip   # 清掉 Zenodo 慢速残片
  : > /tmp/rav.txt
  for i in $(seq -w 1 24); do
    if [ "$i" = 22 ]; then u="https://zenodo.org/records/1188976/files/Video_Speech_Actor_22.zip?download=1"
    else u="https://hf-mirror.com/datasets/HoangPhuc7679/RAVDESS/resolve/main/Video_Speech_Actor_${i}.zip"; fi
    printf '%s\n  out=Video_Speech_Actor_%s.zip\n' "$u" "$i" >> /tmp/rav.txt
  done
  aria2c -c -j 8 -x 8 -s 8 -k 4M --file-allocation=none --summary-interval=120 --max-tries=10 --retry-wait=5 -i /tmp/rav.txt
  # 与 Zenodo 官方记录逐个核对字节数（Zenodo 页面公布值）
  python3 - <<'EOF'
import os
exp={'01':552968353,'02':570673024,'03':567824665,'04':546560009,'05':562966425,'06':568517859,'07':565652404,'08':562573079,
     '09':523489249,'10':565580163,'11':518634370,'12':557928718,'13':501877549,'14':552484059,'15':525205576,'16':562416513,
     '17':551688845,'18':565655520,'19':581121687,'20':561349264,'21':590292896,'23':545177865,'24':595799165}
bad=[k for k,v in exp.items() if not os.path.exists(f'Video_Speech_Actor_{k}.zip') or os.path.getsize(f'Video_Speech_Actor_{k}.zip')!=v]
s22=os.path.getsize('Video_Speech_Actor_22.zip') if os.path.exists('Video_Speech_Actor_22.zip') else 0
print('字节数不符:', bad, '| Actor_22 大小:', s22, '(Zenodo 页面约 560.9 MB)')
EOF
  for z in Video_Speech_Actor_*.zip; do unzip -n -q "$z" '*/01-*' -d "$ROOT/data/RAVDESS/AV" || echo "解压失败 $z"; done
  echo "RAVDESS AV mp4 数: $(find "$ROOT/data/RAVDESS/AV" -name '01-*.mp4' | wc -l)（应为 1440）"
}

weights() {
  cd "$ROOT/weights"
  aria2c -c -x 16 -s 16 -k 4M --file-allocation=none --summary-interval=120 -o vith16-384.pth.tar \
    https://dl.fbaipublicfiles.com/jepa/vith16-384/vith16-384.pth.tar
  ls -la vith16-384.pth.tar
  python3 -c "from huggingface_hub import snapshot_download; snapshot_download('microsoft/wavlm-large', local_dir='wavlm-large')"
  cd "$ROOT/code"
  [ -d vjepa-for-fer/.git ] || { rm -rf vjepa-for-fer; git clone https://github.com/lennarteingunia/vjepa-for-fer.git; }
  [ -d AVTCA/.git ] || { rm -rf AVTCA; git clone https://github.com/shravan-18/AVTCA.git; }
}

cremad  > "$LOG/ff_cremad.log"  2>&1 &
ravdess > "$LOG/ff_ravdess.log" 2>&1 &
weights > "$LOG/ff_weights.log" 2>&1 &
wait
tail -n 4 "$LOG"/ff_*.log
n1=$(find "$ROOT"/data/CREMA-D/VideoFlash -name '*.flv' -size +2k | wc -l)
n2=$(find "$ROOT"/data/RAVDESS/AV -name '01-01-*.mp4' | wc -l)
w=$(stat -c %s "$ROOT/weights/vith16-384.pth.tar" 2>/dev/null || echo 0)
echo "汇总: CREMA-D flv=$n1/7442  RAVDESS mp4=$n2/1440  V-JEPA=$w/10428847322"
[ "$n1" -ge 7400 ] && [ "$n2" -ge 1380 ] && [ "$w" = 10428847322 ]   # 1380 = 允许 Actor_22 暂缺（60 条），稍后补

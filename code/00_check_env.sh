#!/usr/bin/env bash
# 00_check_env.sh —— 检查运行环境（GPU、Python 包、磁盘）
# 用法: bash 00_check_env.sh 2>&1 | tee env_report.txt
echo "===== 时间 ====="; date
echo "===== GPU ====="; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv 2>/dev/null || echo "无 GPU（无卡模式也可以先做数据准备）"
echo "===== CPU 核数 ====="; nproc
echo "===== 内存 ====="; free -h
echo "===== 磁盘 ====="; df -h | grep -vE "tmpfs|overlay|udev" ; df -h "$HOME"
echo "===== Python / PyTorch / CUDA ====="
python3 - <<'EOF'
import sys; print("python", sys.version.split()[0])
try:
    import torch
    print("torch", torch.__version__, "| cuda", torch.version.cuda, "| cuda可用", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("bf16支持", torch.cuda.is_bf16_supported(), "| GPU数", torch.cuda.device_count())
except Exception as e:
    print("torch 未安装:", e)
for m in ["pandas","numpy","scipy","sklearn","transformers","decord","av","cv2","mediapipe","facenet_pytorch","timm"]:
    try:
        mod = __import__(m); print(f"{m:16s}", getattr(mod, "__version__", "ok"))
    except Exception:
        print(f"{m:16s} 未安装")
EOF
echo "===== 工具 ====="
for t in ffmpeg ffprobe git git-lfs tmux wget unzip; do printf "%-8s " "$t"; command -v $t >/dev/null && echo ok || echo "缺失"; done
echo "===== 网络连通（5 秒超时）====="
for u in https://github.com https://gitlab.com https://zenodo.org https://huggingface.co https://hf-mirror.com https://dl.fbaipublicfiles.com https://journals.plos.org; do
  code=$(curl -s -o /dev/null -m 5 -w "%{http_code}" "$u"); printf "%-34s %s\n" "$u" "${code:-超时}"
done
echo "===== 环境检查完成 ====="

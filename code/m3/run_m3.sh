#!/bin/bash
# M3 full run: train (20 epochs, resumable, time-budgeted) -> if all 20 epochs done: eval -> f4
cd /root/aver/m3
BUDGET=${1:-9.6}
python m3_run.py train --epochs 20 --budget-h $BUDGET
DONE=$(python -c "import torch;print(torch.load('run/state.pt',map_location='cpu',weights_only=False)['epoch'])")
echo "epochs done: $DONE"
if [ "$DONE" = "20" ]; then
  python m3_run.py eval && python m3_run.py f4 --k-views 2 && echo ALL_DONE
else
  echo STOPPED_BY_BUDGET
fi

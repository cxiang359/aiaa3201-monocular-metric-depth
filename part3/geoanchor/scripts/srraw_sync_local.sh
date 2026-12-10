#!/usr/bin/env bash
# Local side of the SR-RAW blind test: while data/srraw_train.py downloads, push finished sequences to the server.
L=~/p3_data/srraw_train
R=/data/disk1/scratch/jzhao469/srraw_train
C=/home/zhaojinghan0204/aiaa3201-monocular-metric-depth/part3/geoanchor
S="ssh -o ConnectTimeout=60"
$S cv-a6000 "mkdir -p $R/png"
C2="python3 $C/data/srraw_train.py --workers 24"
while true; do
  running=0; pgrep -f "geoanchor/data/srraw_[t]rain.py --workers" > /dev/null && running=1
  if [ $running = 0 ]; then  # finished only when the downloader printed its summary with zero fetch errors
    if grep -q "FETCH_ERRORS 0" $L/dl.log && grep -q "in the manifest" $L/dl.log; then :; else
      echo "$(date +%T) downloader not running and not complete: restarting (resumes)"
      (cd $L && setsid nohup $C2 > $L/dl.log 2>&1 < /dev/null &); running=1; sleep 20
    fi
  fi
  (cd $L && python3 $C/data/srraw_train.py --manifest_only) | tail -n 1
  for i in 1 2 3; do rsync -a -e "$S" $L/png/ cv-a6000:$R/png/ && break; sleep 30; done
  for i in 1 2 3; do rsync -a -e "$S" $L/z_srraw.json cv-a6000:/data/disk1/scratch/jzhao469/geoanchor/manifests/z_srraw.json && break; sleep 30; done
  echo "$(date +%T) synced $(ls $L/png | wc -l) images"
  [ $running = 0 ] && break
  sleep 300
done
$S cv-a6000 "touch $R/UPLOAD_DONE" && echo UPLOAD_DONE

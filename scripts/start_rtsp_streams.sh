#!/usr/bin/env bash
# Simulate N IP cameras: loop a video into the MediaMTX RTSP server as
# rtsp://localhost:8554/cam0 ... cam{N-1}. Runs on the HOST (needs ffmpeg).
#   bash scripts/start_rtsp_streams.sh 16 media/site_1080p.mp4
#   bash scripts/start_rtsp_streams.sh stop
set -euo pipefail
cd "$(dirname "$0")/.."
PIDS=.rtsp_pids

if [ "${1:-}" = "stop" ]; then
  [ -f "$PIDS" ] && xargs -r kill < "$PIDS" 2>/dev/null || true
  rm -f "$PIDS"
  echo "Stopped camera streams."
  exit 0
fi

N=${1:-8}
VIDEO=${2:-media/sample_1080p_h264.mp4}
[ -f "$VIDEO" ] || { echo "No video at $VIDEO"; exit 1; }
command -v ffmpeg >/dev/null || { echo "Install ffmpeg: sudo apt-get install -y ffmpeg"; exit 1; }

: > "$PIDS"
mkdir -p results/logs
for i in $(seq 0 $((N - 1))); do
  # -re: real-time pace (30 fps like a camera); -c copy: no re-encode, near-zero CPU
  ffmpeg -nostdin -loglevel error -re -stream_loop -1 -i "$VIDEO" -c copy \
    -f rtsp -rtsp_transport tcp "rtsp://localhost:8554/cam$i" \
    > "results/logs/ffmpeg_cam$i.log" 2>&1 &
  echo $! >> "$PIDS"
done
sleep 2
echo "Publishing $N streams: rtsp://localhost:8554/cam0 .. cam$((N - 1))"

# Multi-Stream Real-Time PPE Detection with NVIDIA DeepStream

A YOLOv8s detector fine-tuned to spot safety gear (helmets, vests, gloves, boots, goggles, and their absence) on construction sites, compiled to a TensorRT INT8 engine, and served through an NVIDIA DeepStream pipeline that runs many camera streams on one GPU. Detections are published to Kafka; an annotated tiled view is served over RTSP.

```mermaid
flowchart LR
  subgraph cams[N RTSP cameras]
    c0[cam0] & c1[cam1] & cN[camN]
  end
  cams -->|H.264 over RTSP| dec[nvurisrcbin<br/>NVDEC decode]
  dec -->|NVMM GPU buffers| mux[nvstreammux<br/>batch N frames]
  mux --> inf[nvinfer<br/>YOLOv8s TensorRT INT8<br/>custom parser + NMS]
  inf --> trk[nvtracker<br/>NvDCF IDs]
  trk --> tile[tiler + OSD] --> rtsp[RTSP out :8555]
  trk --> conv[nvmsgconv] --> kafka[(Kafka topic<br/>ppe-detections)]
```

Results from my runs are in [results/RESULTS.md](results/RESULTS.md) (written by `scripts/plot_results.py`).

## Repository

| Path | What it does |
|---|---|
| `training/colab_train.ipynb` | One-click Colab run: fine-tune, evaluate, compare FP32/FP16/INT8, export ONNX, pick calibration images |
| `training/train.py` | Fine-tunes COCO-pretrained YOLOv8s on Construction-PPE |
| `training/evaluate.py` | Per-class mAP for `.pt` or TensorRT `.engine` |
| `training/baseline_person.py` | Before/after on Person, the one class COCO already knows |
| `training/compare_precision.py` | Accuracy and latency of FP32 vs TensorRT FP16 vs INT8 |
| `deepstream/generate_config.py` | Writes the deepstream-app, nvinfer and msgconv configs for N streams |
| `scripts/setup_container.sh` | Builds the DeepStream-Yolo parser library, installs codecs |
| `scripts/start_rtsp_streams.sh` | Simulates N IP cameras with ffmpeg + MediaMTX |
| `scripts/benchmark.py` | Sweeps stream counts and precisions, logs FPS and GPU use to CSV |
| `scripts/plot_results.py` | Chart, Markdown summary and showcase JSON from the CSV |
| `scripts/kafka_consumer.py` | Live summary of detections arriving in Kafka |
| `docker/docker-compose.yml` | DeepStream 7.1, MediaMTX (RTSP) and Kafka on one host |

## Step 1. Train on Google Colab (free T4)

1. Push this folder to GitHub as `deepstream-multistream-detection`.
2. Open `training/colab_train.ipynb` in Colab (File → Open notebook → GitHub), set Runtime → T4 GPU, Run all.
3. About 45–60 minutes later `ppe_artifacts.zip` downloads. It holds `best.pt`, `best.onnx`, `labels.txt`, `calib_images.zip`, the accuracy JSON files and training plots.
4. Copy the JSON files into `results/`; keep the zip for step 3.

Dataset: [Ultralytics Construction-PPE](https://docs.ultralytics.com/datasets/detect/construction-ppe/), 1,000 images (800 train / 200 val), 12 classes, CC BY 4.0. It downloads automatically.

## Step 2. Get a Linux GPU machine

DeepStream needs Linux and an NVIDIA GPU (Turing or newer). See [docs/cloud_setup.md](docs/cloud_setup.md) for an AWS `g4dn.xlarge` (T4, about $0.53/hour). Stop it when you're done.

## Step 3. Set up and run the pipeline

On the GPU machine:

```bash
git clone https://github.com/<you>/deepstream-multistream-detection.git && cd deepstream-multistream-detection
# copy best.onnx, labels.txt and calib_images.zip from the Colab zip into deepstream/models/
docker compose -f docker/docker-compose.yml up -d
docker exec -it ds bash scripts/setup_container.sh
```

First run (4 file streams, INT8; the first start builds the TensorRT engine, 10–30 minutes):

```bash
docker exec -it ds bash -c "python3 deepstream/generate_config.py --streams 4 --precision int8 && \
  cd deepstream && INT8_CALIB_IMG_PATH=calibration.txt INT8_CALIB_BATCH_SIZE=8 deepstream-app -c run_app.txt"
```

You should see `**PERF:` lines with one FPS value per stream every 5 seconds. Ctrl+C to stop.

## Step 4. Benchmark the scaling

```bash
docker exec -it ds python3 scripts/benchmark.py --precisions fp32 fp16 int8 --streams 1 4 8 12 16 20 24 28 32
docker exec -it ds python3 scripts/benchmark.py --precisions int8 --interval 1 --streams 16 24 32
docker exec -it ds python3 scripts/plot_results.py
```

Each run measures 45 seconds after a 15-second warm-up, using DeepStream's own per-stream FPS counters. A stream count counts as real time when the slowest stream still reaches 30 fps. `results/scaling.csv` keeps every run; `results/logs/` keeps every pipeline log.

## Step 5. Live demo: RTSP cameras in, annotated video and Kafka out

Use a real construction-site clip (a free one from Pexels works), converted to camera-like 1080p30 H.264 without B-frames:

```bash
ffmpeg -i site.mp4 -vf "scale=1920:1080,fps=30" -c:v libx264 -preset fast -bf 0 -g 30 -an media/site_1080p.mp4
bash scripts/start_rtsp_streams.sh 8 media/site_1080p.mp4          # 8 simulated cameras
docker exec -it ds bash -c "python3 deepstream/generate_config.py --streams 8 --mode rtsp --sink rtsp --osd --kafka && \
  cd deepstream && deepstream-app -c run_app.txt"
docker exec -it ds python3 scripts/kafka_consumer.py               # second terminal
```

Watch the tiled view at `rtsp://localhost:8555/ds-test` (through an SSH tunnel, see the cloud guide), or record 20 seconds for your portfolio:

```bash
ffmpeg -rtsp_transport tcp -i rtsp://localhost:8555/ds-test -t 20 -c copy results/demo.mp4
bash scripts/start_rtsp_streams.sh stop
```

To confirm the benchmark under live input: `scripts/benchmark.py --mode rtsp --precisions int8 --streams 8 16 24` (start that many camera streams first).

## Design decisions

- **Why fine-tune.** COCO has no helmet, vest or no-helmet classes, so a stock detector cannot do the task at all. On Person, the shared class, `baseline_person.py` measures how much domain data helps even where COCO is already trained.
- **Why DeepStream instead of a Python loop.** Decode (NVDEC), resize, inference, tracking and encode all stay on the GPU in NVMM buffers. Frames never travel to the CPU and back, which is what usually caps OpenCV + PyTorch pipelines at a few streams.
- **Batching.** `nvstreammux` collects one frame from every camera into one buffer, so TensorRT runs one batched call per time step instead of N small calls. `batched-push-timeout` (33 ms, one frame time) stops a slow camera from stalling the others.
- **One engine for every stream count.** The ONNX model has a dynamic batch axis; the engine is built once at batch 32 and reused for any N up to 32, instead of rebuilding per test.
- **INT8.** Calibrated on 500 images from the target dataset, not COCO, so activation ranges match the deployment scene. `compare_precision.py` measures the accuracy cost against FP32 and FP16.
- **Frame skipping.** `interval=1` runs the detector on every other frame; the NvDCF tracker carries boxes and IDs across the skipped frame. The benchmark measures this separately.
- **Kafka over rendered video.** Production consumers need detections, not pixels. OSD and video encode are for monitoring only, and are off in the benchmark.
- **Scaling out.** Past one GPU, run one container per GPU with cameras sharded between them; every node publishes to the same Kafka topic.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `Failed to load custom lib` | Run `scripts/setup_container.sh`; check `CUDA_VER=12.6` for DeepStream 7.1 |
| INT8 engine build fails | `deepstream/calibration.txt` must list absolute image paths; rerun setup |
| No `**PERF` lines / 0 fps in CSV | Read `results/logs/*.log`; usually a wrong model path or a source that failed to open |
| File source won't play | `user_additional_install.sh` did not run; rerun setup |
| No Kafka messages | `docker logs kafka`; the broker must be up before the pipeline starts |

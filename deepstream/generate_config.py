#!/usr/bin/env python3
"""Write deepstream-app configs for N streams.

One script, so the benchmark and the live demo share exactly the same
pipeline and only the knobs under test change.

Examples (run inside the DeepStream container, from the repo root):
  # throughput benchmark: N copies of a file, unsynced, fakesink
  python3 deepstream/generate_config.py --streams 16 --precision int8
  # live demo: N RTSP cameras in, tiled RTSP view out, detections to Kafka
  python3 deepstream/generate_config.py --streams 8 --mode rtsp --sink rtsp --osd --kafka

Outputs deepstream/run_app.txt, run_infer.txt and run_msgconv.txt.
Run with:  cd deepstream && deepstream-app -c run_app.txt
"""
import argparse
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DS_DIR = ROOT / "deepstream"
DS_SDK = Path("/opt/nvidia/deepstream/deepstream")
NETWORK_MODE = {"fp32": 0, "int8": 1, "fp16": 2}


def engine_name(engine_batch: int, precision: str) -> str:
    # DeepStream-Yolo's engine builder saves engines under this name.
    return f"model_b{engine_batch}_gpu0_{precision}.engine"


def infer_config(a) -> str:
    labels = Path(a.labels)
    n_cls = sum(1 for line in labels.read_text().splitlines() if line.strip()) if labels.exists() else a.num_classes
    lines = [
        "[property]",
        "gpu-id=0",
        "net-scale-factor=0.0039215697906911373",
        "model-color-format=0",
        f"onnx-file={a.onnx}",
        f"model-engine-file={engine_name(a.engine_batch, a.precision)}",
        f"labelfile-path={a.labels}",
        # Engine is built once at the largest batch and reused for every N <= it.
        f"batch-size={a.engine_batch}",
        f"network-mode={NETWORK_MODE[a.precision]}",
        f"num-detected-classes={n_cls}",
        f"interval={a.interval}",
        "gie-unique-id=1",
        "process-mode=1",
        "network-type=0",
        "cluster-mode=2",
        "maintain-aspect-ratio=1",
        "symmetric-padding=1",
        "parse-bbox-func-name=NvDsInferParseYoloCuda",
        f"custom-lib-path={a.custom_lib}",
        "engine-create-func-name=NvDsInferYoloCudaEngineGet",
    ]
    if a.precision == "int8":
        lines.insert(6, "int8-calib-file=calib.table")
    lines += [
        "",
        "[class-attrs-all]",
        "nms-iou-threshold=0.45",
        f"pre-cluster-threshold={a.conf}",
        "topk=300",
    ]
    return "\n".join(lines) + "\n"


def sources(a) -> list[str]:
    if a.mode == "file":
        uri = Path(a.video).resolve().as_uri()
        return [
            "[source0]", "enable=1", "type=3",  # multi-URI: N decoders of the same file
            f"uri={uri}", f"num-sources={a.streams}", "gpu-id=0", "cudadec-memtype=0", "",
        ]
    out = []
    for i in range(a.streams):
        out += [
            f"[source{i}]", "enable=1", "type=4",
            f"uri={a.rtsp_base}/cam{i}", "gpu-id=0", "cudadec-memtype=0",
            "latency=200", "select-rtp-protocol=4",  # RTSP over TCP: no packet loss on busy hosts
            "rtsp-reconnect-interval-sec=5", "",
        ]
    return out


def app_config(a) -> str:
    n = a.streams
    rows = int(math.floor(math.sqrt(n)))
    cols = int(math.ceil(n / rows))
    live = a.mode == "rtsp"
    c = [
        "[application]",
        "enable-perf-measurement=1",
        f"perf-measurement-interval-sec={a.perf_interval}",
        "",
        "[tiled-display]",
        "enable=1",
        f"rows={rows}",
        f"columns={cols}",
        "width=1920",
        "height=1080",
        "gpu-id=0",
        "nvbuf-memory-type=0",
        "",
    ]
    c += sources(a)
    c += [
        "[streammux]",
        "gpu-id=0",
        f"live-source={1 if live else 0}",
        f"batch-size={n}",
        # Wait at most ~one frame time for a full batch, then push what arrived.
        "batched-push-timeout=33000",
        "width=1920",
        "height=1080",
        "enable-padding=0",
        "nvbuf-memory-type=0",
        "",
        "[primary-gie]",
        "enable=1",
        "gpu-id=0",
        "gie-unique-id=1",
        "nvbuf-memory-type=0",
        "config-file=run_infer.txt",
        "",
        "[tracker]",
        f"enable={1 if a.tracker else 0}",
        "tracker-width=640",
        "tracker-height=384",
        "gpu-id=0",
        f"ll-lib-file={DS_SDK}/lib/libnvds_nvmultiobjecttracker.so",
        f"ll-config-file={DS_SDK}/samples/configs/deepstream-app/config_tracker_NvDCF_perf.yml",
        "display-tracking-id=1",
        "",
        "[osd]",
        f"enable={1 if a.osd else 0}",
        "gpu-id=0",
        "border-width=2",
        "text-size=14",
        "text-color=1;1;1;1",
        "text-bg-color=0.2;0.2;0.2;1",
        "font=Sans",
        "show-clock=0",
        "nvbuf-memory-type=0",
        "",
    ]
    if a.sink == "fake":
        c += ["[sink0]", "enable=1", "type=1", "sync=0", "gpu-id=0", "nvbuf-memory-type=0", ""]
    else:
        c += [
            "[sink0]", "enable=1", "type=4",  # RTSP server with the tiled, annotated view
            "codec=1", "enc-type=0", "bitrate=6000000", "iframeinterval=30",
            f"rtsp-port={a.rtsp_out_port}", "udp-port=5400", "sync=0", "gpu-id=0", "nvbuf-memory-type=0", "",
        ]
    if a.kafka:
        c += [
            "[sink1]", "enable=1", "type=6",
            "msg-conv-config=run_msgconv.txt",
            "msg-conv-payload-type=1",           # minimal JSON schema
            "msg-conv-msg2p-new-api=1",          # build messages from frame/object metadata
            f"msg-conv-frame-interval={a.kafka_every}",
            f"msg-broker-proto-lib={DS_SDK}/lib/libnvds_kafka_proto.so",
            f"msg-broker-conn-str={a.kafka_host};{a.kafka_port}",
            f"topic={a.kafka_topic}",
            "",
        ]
    c += ["[tests]", f"file-loop={0 if live else 1}", ""]
    return "\n".join(c)


def msgconv_config(a) -> str:
    out = []
    for i in range(a.streams):
        out += [f"[sensor{i}]", "enable=1", "type=Camera", f"id=cam{i}",
                f"location=0;0;0", f"description=site camera {i}", "coordinate=0;0;0", ""]
    return "\n".join(out)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--streams", type=int, default=4)
    p.add_argument("--precision", choices=list(NETWORK_MODE), default="int8")
    p.add_argument("--engine-batch", type=int, default=32, help="max batch the TensorRT engine is built for")
    p.add_argument("--interval", type=int, default=0, help="frames skipped between inferences (tracker fills gaps)")
    p.add_argument("--mode", choices=["file", "rtsp"], default="file")
    p.add_argument("--video", default=str(ROOT / "media" / "sample_1080p_h264.mp4"))
    p.add_argument("--rtsp-base", default="rtsp://localhost:8554")
    p.add_argument("--sink", choices=["fake", "rtsp"], default="fake")
    p.add_argument("--rtsp-out-port", type=int, default=8555)
    p.add_argument("--osd", action="store_true", help="draw boxes (costs GPU time)")
    p.add_argument("--no-tracker", dest="tracker", action="store_false")
    p.add_argument("--kafka", action="store_true")
    p.add_argument("--kafka-host", default="localhost")
    p.add_argument("--kafka-port", type=int, default=9092)
    p.add_argument("--kafka-topic", default="ppe-detections")
    p.add_argument("--kafka-every", type=int, default=30, help="send one message per stream every N frames")
    p.add_argument("--onnx", default=str(DS_DIR / "models" / "best.onnx"))
    p.add_argument("--labels", default=str(DS_DIR / "models" / "labels.txt"))
    p.add_argument("--num-classes", type=int, default=12)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--custom-lib", default=str(ROOT / "DeepStream-Yolo" / "nvdsinfer_custom_impl_Yolo" /
                                              "libnvdsinfer_custom_impl_Yolo.so"))
    p.add_argument("--perf-interval", type=int, default=5)
    p.add_argument("--out-dir", default=str(DS_DIR))
    return p


def main(argv=None) -> None:
    a = build_parser().parse_args(argv)
    if a.streams > a.engine_batch:
        raise SystemExit(f"--streams {a.streams} exceeds --engine-batch {a.engine_batch}")
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "run_infer.txt").write_text(infer_config(a))
    (out / "run_app.txt").write_text(app_config(a))
    (out / "run_msgconv.txt").write_text(msgconv_config(a))
    print(f"Wrote configs for {a.streams} {a.mode} stream(s), {a.precision}, interval={a.interval} in {out}")


if __name__ == "__main__":
    main()

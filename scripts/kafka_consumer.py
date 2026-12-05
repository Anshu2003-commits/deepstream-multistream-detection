#!/usr/bin/env python3
"""Read detections the pipeline publishes to Kafka and print a live summary.

    python3 scripts/kafka_consumer.py --topic ppe-detections

Every few seconds prints messages per second and object counts per class and
per camera; with --raw also prints each message.
"""
import argparse
import json
import time
from collections import Counter

from kafka import KafkaConsumer


def labels_in(msg: dict) -> list[str]:
    # Minimal schema: "objects": ["trackId|left|top|right|bottom|label|...", ...]
    out = []
    for o in msg.get("objects", []):
        if isinstance(o, str):
            parts = o.split("|")
            if len(parts) > 5:
                out.append(parts[5])
        elif isinstance(o, dict):
            out.append(str(o.get("type") or o.get("label") or "object"))
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--bootstrap", default="localhost:9092")
    p.add_argument("--topic", default="ppe-detections")
    p.add_argument("--every", type=float, default=5.0)
    p.add_argument("--raw", action="store_true")
    a = p.parse_args()

    c = KafkaConsumer(a.topic, bootstrap_servers=a.bootstrap, auto_offset_reset="latest",
                      value_deserializer=lambda b: json.loads(b.decode("utf-8", "replace")))
    print(f"Listening on {a.topic} @ {a.bootstrap} (Ctrl+C to stop)")
    n, cls, cams, t0 = 0, Counter(), Counter(), time.time()
    try:
        for m in c:
            msg = m.value
            n += 1
            cams[str(msg.get("sensorId", "?"))] += 1
            cls.update(labels_in(msg))
            if a.raw:
                print(json.dumps(msg)[:400])
            if time.time() - t0 >= a.every:
                dt = time.time() - t0
                print(f"{n / dt:6.1f} msg/s | cameras {len(cams)} | " +
                      ", ".join(f"{k} {v}" for k, v in cls.most_common(8)))
                n, cls, cams, t0 = 0, Counter(), Counter(), time.time()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

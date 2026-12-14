"""Measure CPU time for one prediction on this computer.

Usage:  python scripts/measure_latency.py path/to/photo.jpg [--runs 30]

The first few runs are slower (memory allocation, caches), so they are
discarded as warm-up. We report the median of the timed runs, which is less
affected by background activity than the mean. Timing covers preprocessing
and the forward pass, i.e. what happens after the photo is uploaded.

AI use: written with help from Claude (Anthropic) for Milestone 3; I reviewed, ran and tested it.
"""
import argparse
import platform
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch  # noqa: E402

from src.inference import Predictor  # noqa: E402
from src.preprocessing import open_image  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=5)
    args = parser.parse_args()

    start = time.perf_counter()
    predictor = Predictor()
    load_s = time.perf_counter() - start
    data = Path(args.image).read_bytes()

    def one_prediction():
        t0 = time.perf_counter()
        probs = predictor.probabilities(open_image(data))
        return (time.perf_counter() - t0) * 1000, probs

    for _ in range(args.warmup):
        one_prediction()
    times = []
    for _ in range(args.runs):
        ms, probs = one_prediction()
        times.append(ms)

    top = max(range(len(probs)), key=lambda i: probs[i])
    print(f"Machine: {platform.platform()} | CPU: {platform.processor() or 'unknown'}")
    print(f"Python {platform.python_version()} | torch {torch.__version__} | threads {torch.get_num_threads()}")
    print(f"Model load time: {load_s:.2f} s")
    print(f"Image: {args.image} -> {predictor.classes[top]} ({probs[top]:.3f})")
    print(f"Single prediction over {args.runs} runs (after {args.warmup} warm-up): "
          f"median {statistics.median(times):.1f} ms, mean {statistics.mean(times):.1f} ms, "
          f"min {min(times):.1f} ms, max {max(times):.1f} ms")


if __name__ == "__main__":
    main()

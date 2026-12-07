import argparse
import platform
import re
import subprocess
from importlib import metadata
from pathlib import Path

import pandas as pd


def parser(doc):
    p = argparse.ArgumentParser(description=doc)
    p.add_argument("--data", type=Path, required=True, help="folder holding rgbd_dataset_*")
    p.add_argument("--out", type=Path, default=Path(__file__).parent / "results")
    p.add_argument("--work", type=Path, default=Path(__file__).parent / "work", help="intermediate files")
    p.add_argument("--device", default="cuda", help="cuda, cuda:0 or cpu")
    p.add_argument("--fp32", action="store_true", help="use fp32 instead of fp16 on CUDA")
    return p


def save_csv(rows, path):
    df = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, float_format="%.6g")
    print("wrote", path.name, len(df), "rows", flush=True)
    return df


def record_environment(out, device):
    """Hardware and package versions of the machine running the script."""
    rows = [("os", platform.system() + " " + platform.machine()), ("python", platform.python_version()),
            ("device", device)]
    try:
        q = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                                     "--format=csv,noheader"], text=True).splitlines()[0].split(", ")
        rows += [("gpu", q[0]), ("driver", q[1]), ("gpu_memory", q[2])]
        head = subprocess.check_output(["nvidia-smi"], text=True)
        rows.append(("cuda_version_nvidia_smi", re.search(r"CUDA Version:\s*([\d.]+)", head).group(1)))
    except (OSError, subprocess.CalledProcessError, AttributeError):
        rows.append(("gpu", "none"))
    for pkg in ("torch", "transformers", "ultralytics", "cuvslam", "evo", "opencv-python-headless", "numpy"):
        try:
            rows.append((pkg, metadata.version(pkg)))
        except metadata.PackageNotFoundError:
            rows.append((pkg, "not installed"))
    save_csv(pd.DataFrame(rows, columns=["item", "value"]), out / "environment.csv")

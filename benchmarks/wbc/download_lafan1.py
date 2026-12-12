"""Download clips of the G1 split of the LAFAN1 Retargeting Dataset.

The data (LAFAN1 motion capture retargeted to the Unitree G1, https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset)
is distributed under CC BY-NC-ND 4.0: it is downloaded into ``raw/`` (ignored by Git) and must not be
redistributed. Only CSV files are fetched; no images are involved.

    python benchmarks/wbc/download_lafan1.py                   # the clips used by generate_wbc_problems.py
    python benchmarks/wbc/download_lafan1.py --clips run1_subject2 sprint1_subject2
"""
import argparse
import os
import sys

from huggingface_hub import HfApi, hf_hub_download

REPO = "lvhaidong/LAFAN1_Retargeting_Dataset"
RAW = os.path.join(os.path.dirname(os.path.abspath(__file__)), "raw")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--clips", nargs="*", default=None, help="clip names without extension (default: the clips of generate_wbc_problems.py)")
    ap.add_argument("--out-dir", default=RAW)
    args = ap.parse_args()
    files = sorted(s.rfilename for s in HfApi().dataset_info(REPO).siblings if s.rfilename.startswith("g1/") and s.rfilename.endswith(".csv"))
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from generate_wbc_problems import DEFAULT_CLIPS
    wanted = args.clips or DEFAULT_CLIPS
    files = [f for f in files if os.path.basename(f)[:-4] in wanted]
    os.makedirs(args.out_dir, exist_ok=True)
    for f in files:
        path = hf_hub_download(REPO, f, repo_type="dataset", local_dir=args.out_dir)
        print("downloaded", path)
    print(f"{len(files)} clips in {args.out_dir}; dataset revision {HfApi().dataset_info(REPO).sha}")


if __name__ == "__main__":
    main()

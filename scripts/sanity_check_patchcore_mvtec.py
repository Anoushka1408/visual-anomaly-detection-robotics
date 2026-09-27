"""
Phase 1 sanity check: confirm PatchCore + anomalib actually work end-to-end
on your machine, using ONE small MVTec AD category ("bottle", ~245 MB)
before touching the much bigger Hazards&Robots dataset.

This uses anomalib's built-in MVTecAD datamodule, which downloads and
extracts the category automatically on first run -- no manual registration
needed. (Verified against the installed anomalib source: see
anomalib/data/datamodules/image/mvtecad.py)

Usage:
    python scripts/sanity_check_patchcore_mvtec.py

Equivalent one-liner via the anomalib CLI (does the same thing):
    anomalib train --model Patchcore --data MVTecAD --data.category bottle
"""
from anomalib.data import MVTecAD
from anomalib.models import Patchcore
from anomalib.engine import Engine


def main():
    # 1. Data: auto-downloads MVTec AD's "bottle" category into ./datasets/MVTecAD
    #    num_workers lowered from the anomalib default (8) to 2, and batch sizes
    #    lowered from 32 to 8 -- laptop-friendly settings to avoid the RAM spike
    #    that caused the earlier "OpenBLAS ... memory allocation failed" crash.
    datamodule = MVTecAD(
        root="./datasets/MVTecAD",
        category="bottle",
        train_batch_size=8,
        eval_batch_size=8,
        num_workers=2,
    )

    # 2. Model: PatchCore, off-the-shelf, WideResNet-50 backbone (anomalib default).
    #    coreset_sampling_ratio lowered from the anomalib default (0.1) to 0.01:
    #    this shrinks the memory bank (the thing that was exhausting RAM during
    #    the nearest-neighbour search at test time) to roughly a tenth of the
    #    default size. Detection accuracy may dip very slightly, but this is a
    #    sanity check, not the final experiment -- getting it to run at all
    #    matters more right now.
    model = Patchcore(coreset_sampling_ratio=0.01)

    # 3. Engine: wraps PyTorch Lightning's Trainer
    engine = Engine(default_root_dir="./results/sanity_check")

    # 4. Fit builds the memory bank from normal training images (no backprop
    #    training of the backbone itself -- this is why PatchCore is CPU-feasible)
    engine.fit(datamodule=datamodule, model=model)

    # 5. Test reports image-level AUROC etc. on the held-out test split
    results = engine.test(datamodule=datamodule, model=model)
    print("\n=== Sanity check results (should be close to anomalib's published")
    print("    ~1.00 image-AUROC for the 'bottle' category) ===")
    print(results)


if __name__ == "__main__":
    main()
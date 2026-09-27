# Phase 1 (Weeks 1–2): Environment Setup + First Working Pipeline

## Step 1 — Create the project environment

```bash
# from inside this folder
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

This installs anomalib (which includes PatchCore, ready to use), PyTorch (CPU build is fine to start), faiss-cpu (PatchCore's nearest-neighbour search engine), and the usual data/eval libraries.

If `pip install torch` is slow or huge on your connection, it's normal — PyTorch is a big package (~1–2 GB). Let it finish once; you won't need to reinstall it.

## Step 2 — Verify the install

```bash
python scripts/verify_env.py
```

You want to see `[OK]` next to torch, torchvision, anomalib, faiss-cpu, opencv-python, albumentations, scikit-learn. `CUDA available: False` is expected and fine on a laptop without an NVIDIA GPU — PatchCore doesn't train the backbone with backprop, it just extracts features and does nearest-neighbour search, so CPU is workable for Phase 1.

## Step 3 — Sanity-check PatchCore end-to-end on a small, known dataset

Before touching the 21 GB Hazards&Robots dataset, confirm the whole pipeline (data → PatchCore → evaluation) actually works, using MVTec AD's smallest category ("bottle", ~245 MB), which anomalib downloads for you automatically — no manual registration on the MVTec site needed for this step:

```bash
python scripts/sanity_check_patchcore_mvtec.py
```

This will:
1. Download and extract the "bottle" category into `./datasets/MVTecAD/`
2. Build a PatchCore memory bank from the normal (non-defective) training images
3. Report image-level AUROC on the test split

Expect it to take a few minutes on CPU and to report an AUROC close to anomalib's published ~1.00 for this category (see the benchmark table in `anomalib`'s own PatchCore docs). If you get a number in that range, your environment is confirmed working end-to-end — this is your Phase 1 checkpoint.

## Step 4 — Download the Hazards&Robots dataset (small subset first)

Source (verify any time): https://zenodo.org/records/7859211 (CC-BY-4.0)

```bash
chmod +x scripts/download_hazards_robots.sh
./scripts/download_hazards_robots.sh ./data/hazards_robots
```

By default this pulls only the small files (~800 MB total: metadata, CLIP embeddings, validation set) — enough to start exploring the data and writing your data-loading code without committing laptop disk space to the full 21.2 GB. Each file's checksum (MD5) is verified automatically after download.

When you're ready for the full training set, run:
```bash
./scripts/download_hazards_robots.sh ./data/hazards_robots --full
```
This adds `training_set.zip` (2.9 GB). Leave `test_set.zip` (8.3 GB) and `training_mixed_set.zip` (9.2 GB) for later — download those on Colab or a machine with more disk once your data-loading pipeline is proven on the smaller files.

## Step 5 — Explore the data structure

Unzip what you downloaded and look at it before writing any pipeline code:

```bash
cd data/hazards_robots
unzip metadata.zip -d metadata
unzip embeddings.zip -d embeddings
unzip validation_set.zip -d validation_set
```

Open `metadata/` and check the CSV annotation format, and look at a few images in `validation_set/` directly. Understanding the real folder/label structure now will save you time when you adapt it to anomalib's `Folder` datamodule format (normal images in one folder, anomalous in another) in Phase 2.

---

## Phase 1 checkpoint — you're done here when:

- [ ] `scripts/verify_env.py` shows all green
- [ ] `scripts/sanity_check_patchcore_mvtec.py` runs and reports an AUROC near 1.0
- [ ] You have the small Hazards&Robots files downloaded and unzipped
- [ ] You've opened the metadata CSVs and a handful of images and understand the label structure

Reformatting Hazards&Robots into anomalib's `Folder` datamodule format (normal/abnormal directories) and running PatchCore on it for the first time, to get your first real number to compare against the published autoencoder baseline (~80–84% accuracy). Ask me when you're ready and I'll build that step the same way — verified against the real data structure you just downloaded, not assumed.
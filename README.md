## SPCL: Structure-Preserving Multi-Physical-View Augmentation for Unsupervised Acoustic Representation Learning

This repository contains the implementation of our paper:

**SPCL: Structure-Preserving Multi-Physical-View Augmentation for Unsupervised Acoustic Representation Learning**, accepted to **AAAI 2027**.

## What is included

- A 1D CNN + Transformer encoder for temporal waveform.
- A standard five-layer 2D CNN encoder for the complete CIR map.
- Two MLP projection heads that map both views to 256-dimensional embeddings.
- Bidirectional waveform-to-CIR and CIR-to-waveform InfoNCE losses.
- Physical reconstruction of the delta energy envelope and delta distance profile.
- A frozen-backbone downstream MLP using concatenated waveform and CIR embeddings.
- Command-line switches for the ablations reported in the paper.

The old common/private split, decorrelation loss, change-distribution loss,
axis-specific CIR branches, axial attention, and recurrent downstream head have
been removed.

## Data format

The CSV file contains two columns:

```text
path,label
/path/to/sample.mat,0
```

Each MATLAB file must contain:

- `waveform`: a one-dimensional waveform.
- `cir`: a two-dimensional CIR map.

The loader retains the original uploaded-code defaults:

- waveform: `1 x 72000`
- CIR: `1 x 480 x 149`

The dimensions remain configurable from the command line. If the final paper
experiments use `1 x 57600` and `1 x 480 x 119`, pass
`--waveform_len 57600 --cir_t 119` to both training scripts.

## Install

```bash
pip install -r requirements.txt
```

## Quick check

```bash
python smoke_test.py
```

## Prepare CSV files

```bash
python tools/make_csv_from_data.py \
  --data_root ./data \
  --out_csv ./csv/all.csv
```

```bash
python tools/split_csv.py \
  --input_csv ./csv/all.csv \
  --out_dir ./csv/pretrain \
  --train_ratio 0.9 \
  --seed 42 \
  --stratified
```

## Unsupervised pre-training

```bash
python train_pretrain.py \
  --train_csv ./csv/pretrain/train.csv \
  --val_csv ./csv/pretrain/val.csv \
  --save_dir ./runs/spcl_pretrain \
  --epochs 300 \
  --batch_size 32 \
  --lr 3e-4 \
  --lambda_contrastive 1.0 \
  --lambda_reconstruction 0.5 \
  --amp
```

For the dimensions currently written in the paper, add:

```bash
--waveform_len 57600 --cir_d 480 --cir_t 119
```

## Downstream evaluation

The pre-trained SPCL network is frozen. The two 256-dimensional projected
features are concatenated and passed to a two-layer MLP classifier.

```bash
python train_downstream.py \
  --train_csv ./csv/downstream/train.csv \
  --val_csv ./csv/downstream/val.csv \
  --test_csv ./csv/downstream/test.csv \
  --pretrained ./runs/spcl_pretrain/checkpoints/best.pt \
  --save_dir ./runs/spcl_downstream \
  --num_classes 10 \
  --epochs 100 \
  --batch_size 32 \
  --lr 1e-3 \
  --amp
```

The dimensional arguments used here must match pre-training.

## Ablations

Waveform-to-CIR only:

```bash
--disable_cir_to_wave --disable_reconstruction
```

CIR-to-waveform only:

```bash
--disable_wave_to_cir --disable_reconstruction
```

Waveform-to-CIR with physical reconstruction:

```bash
--disable_cir_to_wave
```

CIR-to-waveform with physical reconstruction:

```bash
--disable_wave_to_cir
```

Bidirectional contrastive learning without reconstruction:

```bash
--disable_reconstruction
```

Full SPCL uses no ablation switch.

Additional view-level reconstruction switches are available:

```bash
--disable_wave_reconstruction
--disable_cir_reconstruction
```

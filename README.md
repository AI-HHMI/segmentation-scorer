# segmentation scorer
Testing the development of a quality metric for masks

Overall outline:
- scripts/train.py entry script
- get a triplet of samples
  - should load a sample S from the miao dataloader
  - label S the "better" sample
  - corrupt the mask of S to generate the "worse" sample
  - pick one of "better" or "worse" sample to have "anchor" sample
  - use same augmentation for better and worse samples, and different augmentation for anchor sample
- run architecture to get a score for each of the samples
  - run mia muvit on each of the volumes to get embedding
  - encode the mask sequences as embedding
  - cross attention of each mask with volume embedding 
  - attention pooling of resulting latent vectors to get score per mask sequence
- supervise with triplet loss
  - minimize difference in scores between better 

Reference repositories:
- https://github.com/AI-HHMI/mia-muvit (core architecture)
- https://github.com/AI-HHMI/miao (data loader) 
- https://github.com/AllenNeuralDynamics/posetail (similar scorer architecture for pose)
- https://github.com/warpem/miss-alignment (original triplet loss for quality ranking)
- https://github.com/facebookresearch/sam2 (effective mask encoding)

## Loading a checkpoint and scoring a volume

Training (`scripts/train.py`) writes Lightning checkpoints under `<output_dir>/wandb/run-*/checkpoints/`.
Load one with `SegScorer.load_from_checkpoint`; the inner `model` is what does the scoring:

```python
import torch
from segscorer.lightning_module import SegScorer

module = SegScorer.load_from_checkpoint("path/to/epoch474.ckpt", map_location="cpu")
model = module.model.to("cuda").eval()
```

Run from the repo with the pixi environment (`pixi run python ...`).
The pretrained muvit encoder is fetched from Hugging Face when the model is built. Without a token (e.g. on the cluster) point at the local cache and go offline:
`export HF_HOME=<hf cache dir> HF_HUB_OFFLINE=1`.

### Scoring with the scripts

`scripts/score_volume.py` tiles a miao volume into a non-overlapping 96^3 grid, scores every label id in each patch
(at least 64 voxels spanning at least 3 z-slices) as a single-instance mask, and writes one row per (patch, segment) to `shard_NNN.npz`:

```
pixi run python scripts/score_volume.py --ckpt path/to/epoch474.ckpt \
    --config configs/data/<volume>_full.yaml --shard 0 --nshards 1 --out out_dir
```

- `--config` is a miao config with sequential sampling. The image and the label volume must share one zarr (the label group is the miao `label_key`).
- Scores of a segment from several patches are merged with `scripts/score_to_zarr.py`
  (`wmean_n2000`: voxel-weighted mean over patches holding at least 2000 voxels of the segment), which also writes `segments.csv` and a per-voxel score zarr.
- On the cluster, `scripts/score_submit.sh <ckpt> <miao config> <label group> <out dir> [nshards]` runs the whole chain as an LSF array.

### Scoring in Python

This is the loop `score_volume.py` runs for one patch `s` from a miao `VolumeDataset`:

```python
import numpy as np, torch
from miao import VolumeDataset, load_config

ds = VolumeDataset(load_config("configs/data/<volume>_full.yaml"))
s = ds[0]                                           # one 96^3 patch

with torch.inference_mode():
    img = s["img"].float()[None].cuda()             # (1, L, C, X, Y, Z)
    bbox = s["bbox"].float()[None].cuda()
    px = s["pixel_size"].float()[None].cuda()       # nm per voxel; the scale-aware encoder needs it
    vt, vc = model.encode_volume(img, bbox, px)     # encode the volume once per patch

    label = s["label"][0].numpy()                   # (X, Y, Z) integer ids, 0 = background
    ids = [i for i in np.unique(label) if i != 0]
    mask = torch.from_numpy(np.stack([label == i for i in ids])).cuda().to(torch.uint8)   # (B, X, Y, Z)
    present = torch.ones(len(ids), mask.shape[-1], dtype=torch.bool, device="cuda")       # (B, Z)
    score, precision = model.score(vt.expand(len(ids), -1, -1), vc.expand(len(ids), -1, -1), mask, present)
```

`score` has one value per segment, and higher means a better segment. `scripts/score_volume.py` additionally drops segments below its voxel and slice minimums before scoring.
The image tensor must keep a channel axis (`output_axes: lcxyz`).
Crops that store several channels need a single-channel view first, otherwise the model receives a 4D image and fails inside the encoder.

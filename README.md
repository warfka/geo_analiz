# Geo Analiz

Starter neural-network pipeline for detecting new islands around Novaya Zemlya
from multimodal satellite imagery.

The project follows the provided research plan:

- multiclass semantic segmentation: ice/snow, water, bare land, transition;
- Sentinel-2/Sentinel-1/DEM/index feature stacks;
- index-threshold baseline for comparison;
- U-Net baseline and Siamese U-Net for two-date change detection;
- post-processing that turns class maps into event-level island candidates.

## Install

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .
```

For GPU training, install the PyTorch build that matches your CUDA version first,
then run `pip install -e .`.

## Data layout

Training is manifest-based. A segmentation manifest is a CSV with paths relative
to the manifest directory or to `data.root`:

```csv
image,mask
patches/s2_s1_dem_0001.tif,masks/mask_0001.tif
patches/s2_s1_dem_0002.npy,masks/mask_0002.npy
```

Change-detection training uses:

```csv
early_image,late_image,change_mask
pairs/2019_0001.tif,pairs/2023_0001.tif,change_masks/0001.tif
```

Expected segmentation classes:

| id | class |
|---:|---|
| 0 | ice_snow |
| 1 | water |
| 2 | bare_land |
| 3 | transition |
| 255 | ignore/no-data |

Default channel order before adding indices:

```text
B02,B03,B04,B08,B11,B12,SAR_CO,SAR_CROSS,DEM
```

The loader can append NDSI, NDWI, MNDWI, Red/SWIR and NIR/SWIR features.

## Download a starter public dataset

The downloader uses Element 84 Earth Search STAC for Sentinel-2 and DEM, and
Planetary Computer Data API for Sentinel-1 HH/HV bbox crops. It cuts local NPY
patches and creates weak pseudo-masks from spectral indices plus Sentinel-2 SCL:
cloud/no-data pixels are ignored and SCL snow/ice becomes class `0`.

```powershell
python -m geo_analiz.download_data `
  --max-items 1 `
  --patches-per-item 16 `
  --patch-size 128 `
  --with-sentinel1 `
  --sentinel1-source planetary-computer
```

Then build manifests from the downloaded patches:

```powershell
python -m geo_analiz.prepare_manifests `
  --root data `
  --images-dir data/downloaded/patches `
  --masks-dir data/downloaded/masks `
  --output-dir data/downloaded/manifests `
  --validate
```

## Download balanced Planetary Computer patches

For smaller bbox crops without downloading whole Sentinel-2 tiles, use the
Planetary Computer patch downloader. It writes 9-channel NPY stacks
(`Sentinel-2 + Sentinel-1 + DEM`) and masks with class `0` for SCL snow/ice.
By default it rejects patches with empty Sentinel-1 or DEM channels.

```powershell
python -m geo_analiz.download_pc_patches `
  --output-root data/pc_s1_ice_extra `
  --target-patches 40 `
  --attempts-per-item 80 `
  --items-per-aoi 2 `
  --aoi north_cape_land_ice_2023 `
  --patch-size 128 `
  --cloud-cover-lt 35 `
  --seed 2026 `
  --max-ignore-fraction 0.45
```

Combine and filter several downloaded datasets into clean manifests:

```powershell
python -m geo_analiz.filter_stack_manifests `
  --root data `
  --dataset pc_balanced `
  --dataset pc_s1_ice_probe `
  --dataset pc_s1_ice_extra `
  --output-dir data/pc_s1_ice_combined/manifests `
  --seed 42
```

## Train segmentation

First build manifests from prepared patches and masks:

```powershell
python -m geo_analiz.prepare_manifests `
  --root data `
  --images-dir data/patches `
  --masks-dir data/masks `
  --output-dir data/manifests `
  --validate
```

```powershell
python -m geo_analiz.train `
  --config configs/default.yaml `
  --train-manifest data/manifests/train.csv `
  --val-manifest data/manifests/val.csv `
  --output-dir runs/unet_s2_s1
```

Current Sentinel-1 + ice run:

```powershell
python -m geo_analiz.train `
  --config configs/pc_balanced.yaml `
  --train-manifest data/pc_s1_ice_combined/manifests/train.csv `
  --val-manifest data/pc_s1_ice_combined/manifests/val.csv `
  --output-dir runs/pc_s1_ice_unet
```

Local run summary:

- clean manifests: `data/pc_s1_ice_combined/manifests`;
- split: 59 train, 13 validation, 13 test patches;
- checkpoint: `runs/pc_s1_ice_unet/best.pt`;
- best validation macro IoU: `0.4159` at epoch 8;
- test macro IoU: `0.5818`, overall accuracy: `0.8732`;
- quick inference outputs: `runs/pc_s1_ice_unet/test_pred.npy` and
  `runs/pc_s1_ice_unet/test_prob.npy`;
- local storage used after this run: about `2.10 GB` in `data/` and `0.14 GB`
  in `runs/`.

## Train two-date change detection

Set `task: change_detection` and `model.name: siamese_unet` in a copy of the
config, then run:

```powershell
python -m geo_analiz.train `
  --config configs/change_detection.yaml `
  --train-manifest data/manifests/change_train.csv `
  --val-manifest data/manifests/change_val.csv `
  --output-dir runs/siamese_change
```

## Predict a class map

```powershell
python -m geo_analiz.predict `
  --checkpoint runs/unet_s2_s1/best.pt `
  --image data/scenes/late_summer_stack.tif `
  --output outputs/late_summer_classes.tif `
  --prob-output outputs/late_summer_probs.tif
```

## Index baseline

```powershell
python -m geo_analiz.baseline `
  --image data/scenes/late_summer_stack.tif `
  --output outputs/index_baseline_classes.tif
```

## Detect island candidates

```powershell
python -m geo_analiz.detect_islands `
  --early-map outputs/early_classes.tif `
  --late-map outputs/late_classes.tif `
  --land-prob outputs/late_summer_probs.tif `
  --output outputs/island_candidates.geojson
```

The detector keeps late-date bare-land connected components that were not land
on the early date and have a water-rich ring around them. It writes candidate
metadata that can be inspected in QGIS.

# Wheat Canopy Segmentation

Compare classical graph cut, supervised pixel classifiers, and neural networks on the Eschikon Wheat Segmentation dataset. The workflows now run as Python scripts from this directory.

| Entry point | Experiment |
| --- | --- |
| `preprocess_data.py` | Optionally prepare separate image and mask folders. |
| `classical.py` | SLIC and graph cut, validation grid search, test masks, and error overlays. |
| `train_pixel.py` | Random Forest and linear SVM, feature-family comparison on validation data, and held-out evaluation. |
| `feature_ablation.py` | Random Forest feature importance and three feature subsets. |
| `deep.py` | Train and evaluate U-Net, U-Net with scSE decoder attention, DeepLabV3+, and FPN, with and without flip TTA. |

`data.py` handles pairing, foreground polarity, and Excess Green. `plots.py` writes figures for all three methods. `features.py`, `pixel_models.py`, `deep_data.py`, `deep_models.py`, and `metrics.py` hold the reusable model and evaluation components.

## Run

Download the [EWS dataset](https://doi.org/10.3929/ethz-b-000512332) and extract it to `EWS-Dataset/` with `train/`, `validation/`, and `test/` below it. Supply any other location with `--data`.

~~~bash
python -m pip install -r requirements.txt
python classical.py --data EWS-Dataset
python train_pixel.py --data EWS-Dataset
python feature_ablation.py --data EWS-Dataset
~~~

Add `--tune` to the graph-cut command to run its validation sweep. To use a prepared layout, run `python preprocess_data.py --data EWS-Dataset --output data` and pass `--data data` to the experiment scripts.

~~~bash
python -m pip install -r requirements-deep.txt
python deep.py all --data EWS-Dataset
~~~

Use the `train` or `evaluate` stage of `deep.py` individually, or select models with `--models`. Use `--no-pretrained` to initialize models without fetching encoder weights. Figures, checkpoints, and metric tables are generated under `outputs/` unless an alternative is supplied.

## Behavior in this release

All branches now treat black mask pixels as canopy by default. The original pixel and neural notebooks thresholded white pixels as the positive class. Use `--foreground white` to inspect that convention. The neural scripts explicitly normalize all four channels and configure decoder attention with `decoder_attention_type="scse"`. The original notebook supplied `attention_activation`, which is not the U-Net decoder attention option in [Segmentation Models PyTorch 0.5.0](https://smp.readthedocs.io/en/v0.5.0/models.html#unet). Use fresh checkpoints for the scSE variant. Historical portfolio scores describe the original runs.

# FaultSeg3D synthetic training and validation data

The synthetic seismic volumes and fault labels used to train and validate this PyTorch port come from Xinming Wu's original FaultSeg3D project. Thanks to the original authors for making the data available. [Original GitHub repository](https://github.com/xinwucwp/faultSeg) · [Upstream dataset instructions](https://github.com/xinwucwp/faultSeg#dataset) · [Upstream download folder](https://drive.google.com/drive/folders/1FcykAxpqiy2NpLP1icdatrrSQgLRXLP8) · [Original paper](https://doi.org/10.1190/geo2018-0646.1)

## Directory layout

Download and extract the training and validation datasets, then arrange the files under `data/` in your **training working directory**. See the [retraining instructions](../README.md#retraining) for the command and a working directory example.

```text
data/
├── train/
│   ├── seis/          # 0.dat through 199.dat, synthetic seismic amplitudes
│   └── fault/         # 0.dat through 199.dat, paired fault labels
└── validation/
    ├── seis/          # 0.dat through 19.dat, synthetic seismic amplitudes
    └── fault/         # 0.dat through 19.dat, paired fault labels
```

Within each split, a file in `seis/` pairs with the identically numbered file in `fault/`. The loader reads each `.dat` file as `float32` and reshapes it to `128 × 128 × 128`. Keep the upstream filenames and follow the provider's applicable terms for data use and redistribution.

For the F3 field-data example, obtain `F3.npy` from FaultSSL's Quick start and place it one directory above the repository root. The inference script uses this file as input. [FaultSSL data download](https://github.com/douyimin/FaultSSL#quick-start)

# TVE-Net

Code for ["Driven by Textual Knowledge: A Text-View Enhanced Knowledge Transfer Network for Lung Infection Region Segmentation"](https://www.sciencedirect.com/science/article/abs/pii/S1361841525001720), published in Medical Image Analysis (MedIA), 2025.


## Environment

Install dependencies:

```bash
pip install -r requirements.txt
```

Main packages:

- `torch`
- `torchvision`
- `pytorch-lightning`
- `transformers`
- `monai`
- `pandas`
- `opencv-python`

## Data Preparation

The code expects CSV files with at least the following columns:

- `Image`
- `Description`

The dataset directory should be organized like this:

```text
data/
└── QaTa-Cov19/
    ├── prompt/
    │   ├── train.csv
    │   ├── val.csv
    │   └── test.csv
    ├── Train/
    │   ├── img/
    │   └── labelcol/
    ├── Val/
    │   ├── img/
    │   └── labelcol/
    └── Test/
        ├── img/
        └── labelcol/
```

Notes:

- `img/` stores input images
- `labelcol/` stores binary masks
- the CSV `Image` column should match the mask file name convention used by the loader

## Pretrained Backbones

This repository does not include pretrained weights. Before training or testing, make sure the following resources are available locally or downloadable through `transformers`:

- `convnext-tiny-224`
- `BiomedVLP-CXR-BERT-specialized`

By default, [`config/training.yaml`](./config/training.yaml) points to local relative paths under `./pretrained/`.


## Training

```bash
python train.py --config ./config/training.yaml
```

Checkpoints are saved to the directory specified by `model_save_path`.

## Evaluation

```bash
python evaluate.py --config ./config/training.yaml
```

Set `ckpt_path` in the config file to the checkpoint you want to evaluate.



## Citation

If you find this project useful, please consider citing:

```bibtex
@article{fang2025driven,
  title={Driven by textual knowledge: A Text-View Enhanced Knowledge Transfer Network for lung infection region segmentation},
  author={Fang, Lexin and Li, Xuemei and Xu, Yunyang and Zhang, Fan and Zhang, Caiming},
  journal={Medical Image Analysis},
  volume={103}
  year={2025}
}
```

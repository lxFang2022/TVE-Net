import argparse
import os

import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader

from engine.wrapper import TVENetModule
from utils.config import load_cfg_from_cfg_file
from utils.dataset import TVEDataset


def get_parser():
    parser = argparse.ArgumentParser(description="TVE-Net evaluation")
    parser.add_argument("--config", default="./config/training.yaml", type=str, help="config file")
    args = parser.parse_args()
    return load_cfg_from_cfg_file(args.config)


if __name__ == "__main__":
    args = get_parser()

    test_ds = TVEDataset(
        csv_path=args.test_csv_path,
        root_path=args.test_root_path,
        tokenizer_name=args.tokenizer_name,
        image_size=args.image_size,
        mode="test",
        image_column=args.image_column,
        text_column=args.text_column,
        image_subdir=args.test_image_subdir,
        mask_subdir=args.test_mask_subdir,
        prompt_max_len=args.prompt_max_len,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.valid_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    model = TVENetModule(args)
    if not os.path.isfile(args.ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {args.ckpt_path}")
    state_dict = torch.load(args.ckpt_path, map_location="cpu")
    model.load_state_dict(state_dict["state_dict"], strict=True)

    accelerator = "gpu" if torch.cuda.is_available() else "cpu"
    trainer = pl.Trainer(accelerator=accelerator, devices=1)
    trainer.test(model, test_loader)


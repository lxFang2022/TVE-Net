import argparse
import os

import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from torch.utils.data import DataLoader

from engine.wrapper import TVENetModule
from utils.config import load_cfg_from_cfg_file
from utils.dataset import TVEDataset


def get_parser():
    parser = argparse.ArgumentParser(description="TVE-Net training")
    parser.add_argument("--config", default="./config/training.yaml", type=str, help="config file")
    args = parser.parse_args()
    return load_cfg_from_cfg_file(args.config)


if __name__ == "__main__":
    args = get_parser()
    pl.seed_everything(42, workers=True)

    train_ds = TVEDataset(
        csv_path=args.train_csv_path,
        root_path=args.train_root_path,
        tokenizer_name=args.tokenizer_name,
        image_size=args.image_size,
        mode="train",
        image_column=args.image_column,
        text_column=args.text_column,
        image_subdir=args.image_subdir,
        mask_subdir=args.mask_subdir,
        prompt_max_len=args.prompt_max_len,
    )
    val_ds = TVEDataset(
        csv_path=args.val_csv_path,
        root_path=args.val_root_path,
        tokenizer_name=args.tokenizer_name,
        image_size=args.image_size,
        mode="valid",
        image_column=args.image_column,
        text_column=args.text_column,
        image_subdir=args.image_subdir,
        mask_subdir=args.mask_subdir,
        prompt_max_len=args.prompt_max_len,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.train_batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.valid_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    model = TVENetModule(args)
    os.makedirs(args.model_save_path, exist_ok=True)

    checkpoint = ModelCheckpoint(
        dirpath=args.model_save_path,
        filename=args.model_save_filename,
        monitor="val_loss",
        save_top_k=1,
        mode="min",
    )
    early_stop = EarlyStopping(monitor="val_loss", patience=args.patience, mode="min")

    accelerator = "gpu" if torch.cuda.is_available() else "cpu"
    trainer = pl.Trainer(
        logger=True,
        min_epochs=args.min_epochs,
        max_epochs=args.max_epochs,
        accelerator=accelerator,
        devices=1,
        callbacks=[checkpoint, early_stop],
        enable_progress_bar=True,
        gradient_clip_val=0.1,
        gradient_clip_algorithm="norm",
    )

    trainer.fit(model, train_loader, val_loader)


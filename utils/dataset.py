import os
import random

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from transformers import AutoTokenizer


class TVEDataset(Dataset):
    def __init__(
        self,
        csv_path,
        root_path,
        tokenizer_name,
        image_size=(224, 224),
        mode="train",
        image_column="Image",
        text_column="Description",
        image_subdir="img",
        mask_subdir="labelcol",
        prompt_max_len=24,
    ):
        super().__init__()
        self.mode = mode
        self.root_path = root_path
        self.image_size = tuple(image_size)
        self.image_column = image_column
        self.text_column = text_column
        self.image_subdir = image_subdir
        self.mask_subdir = mask_subdir
        self.prompt_max_len = prompt_max_len

        self.data = pd.read_csv(csv_path)
        self.image_list = list(self.data[self.image_column])
        self.caption_list = list(self.data[self.text_column])
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=True)

    def __len__(self):
        return len(self.image_list)

    @staticmethod
    def _load_image(path, size, mode):
        resample = Image.BICUBIC if mode == "image" else Image.NEAREST
        image = Image.open(path).convert("L")
        image = image.resize(size, resample=resample)
        return np.asarray(image)

    @staticmethod
    def _normalize_image(image):
        image = image.astype(np.float32)
        image = image / 255.0
        mean = float(image.mean())
        std = float(image.std())
        if std < 1e-6:
            std = 1.0
        image = (image - mean) / std
        return image

    def __getitem__(self, idx):
        image_name = self.image_list[idx]
        caption = self.caption_list[idx]

        image_path = os.path.join(self.root_path, self.image_subdir, image_name.replace("mask_", ""))
        mask_path = os.path.join(self.root_path, self.mask_subdir, image_name)

        image = self._load_image(image_path, self.image_size, "image")
        mask = self._load_image(mask_path, self.image_size, "mask")

        image = self._normalize_image(image)
        mask = (mask > 0).astype(np.float32)

        if self.mode == "train" and random.random() < 0.5:
            image = np.flip(image, axis=1).copy()
            mask = np.flip(mask, axis=1).copy()

        token_output = self.tokenizer.encode_plus(
            caption,
            padding="max_length",
            max_length=self.prompt_max_len,
            truncation=True,
            return_attention_mask=True,
            return_tensors="pt",
        )

        image = torch.from_numpy(image).unsqueeze(0)
        mask = torch.from_numpy(mask).unsqueeze(0)
        text = {
            "input_ids": token_output["input_ids"].squeeze(0),
            "attention_mask": token_output["attention_mask"].squeeze(0),
        }

        return [image, text], mask, image_name


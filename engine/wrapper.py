import torch
import torch.nn as nn
import pytorch_lightning as pl
from monai.losses import DiceCELoss

from utils.model import TVENet


def binary_stats(preds, target, eps=1e-6):
    preds = preds.float().view(preds.shape[0], -1)
    target = target.float().view(target.shape[0], -1)
    tp = (preds * target).sum(dim=1)
    fp = (preds * (1 - target)).sum(dim=1)
    fn = ((1 - preds) * target).sum(dim=1)
    tn = ((1 - preds) * (1 - target)).sum(dim=1)
    acc = (tp + tn) / (tp + tn + fp + fn + eps)
    dice = (2 * tp) / (2 * tp + fp + fn + eps)
    iou = tp / (tp + fp + fn + eps)
    return acc.mean(), dice.mean(), iou.mean()


class TVENetModule(pl.LightningModule):
    def __init__(self, args):
        super().__init__()
        self.model = TVENet(args.vision_type, args.project_dim)
        self.lr = args.lr
        self.gram_weight = getattr(args, "gram_weight", 0.25)
        self.loss_fn = DiceCELoss(sigmoid=True)
        self.save_hyperparameters()

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=200, eta_min=1e-6)
        return {"optimizer": optimizer, "lr_scheduler": scheduler}

    def gram_loss(self, promap_features_gram, ids):
        if len(promap_features_gram) == 0 or ids.numel() == 0:
            return torch.tensor(0.0, device=ids.device)
        if ids.shape[0] <= 1:
            return torch.tensor(0.0, device=ids.device)

        sim_mask = (ids >= ids.mean()).float()
        pair_losses = []
        batch_size = ids.shape[0]
        for layer_grams in promap_features_gram:
            for i in range(batch_size):
                for j in range(i + 1, batch_size):
                    if sim_mask[i, j] <= 0:
                        continue
                    diff = nn.functional.l1_loss(layer_grams[i], layer_grams[j])
                    pair_losses.append(diff * sim_mask[i, j])
        if not pair_losses:
            return torch.tensor(0.0, device=ids.device)
        return torch.stack(pair_losses).mean()

    def shared_step(self, batch, batch_idx, stage):
        x, y, image_name = batch
        logits, promap_features_gram, ids = self.model(x, batch_idx)

        seg_loss = self.loss_fn(logits, y)
        gram_loss = self.gram_loss(promap_features_gram, ids)
        loss = (1.0 - self.gram_weight) * seg_loss + self.gram_weight * gram_loss

        preds = (torch.sigmoid(logits) > 0.5).float()
        acc, dice, iou = binary_stats(preds, y)

        self.log(f"{stage}_loss", loss, prog_bar=True, on_step=False, on_epoch=True)
        self.log(f"{stage}_acc", acc, prog_bar=(stage != "train"), on_step=False, on_epoch=True)
        self.log(f"{stage}_dice", dice, prog_bar=True, on_step=False, on_epoch=True)
        self.log(f"{stage}_iou", iou, prog_bar=False, on_step=False, on_epoch=True)

        return loss

    def training_step(self, batch, batch_idx):
        return self.shared_step(batch, batch_idx, "train")

    def validation_step(self, batch, batch_idx):
        return self.shared_step(batch, batch_idx, "val")

    def test_step(self, batch, batch_idx):
        return self.shared_step(batch, batch_idx, "test")


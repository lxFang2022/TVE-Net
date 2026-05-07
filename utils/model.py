import math

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from monai.networks.blocks.dynunet_block import UnetOutBlock
from monai.networks.blocks.upsample import SubpixelUpsample
from transformers import AutoModel

from .layers import GuideDecoder


class VisionModel(nn.Module):
    def __init__(self, vision_type, project_dim):
        super().__init__()
        self.model = AutoModel.from_pretrained(vision_type, output_hidden_states=True, trust_remote_code=True)
        self.project_head = nn.Linear(768, project_dim)

    def forward(self, x):
        output = self.model(x, output_hidden_states=True)
        pooled = output["pooler_output"]
        if pooled.dim() == 1:
            pooled = pooled.unsqueeze(0)
        project = self.project_head(pooled)
        return {"feature": output["hidden_states"], "project": project}


class TVENet(nn.Module):
    def __init__(self, vision_type, project_dim=768):
        super().__init__()
        self.encoder = VisionModel(vision_type, project_dim)
        self.alpha_scales = nn.Parameter(torch.randn(6), requires_grad=True)
        self.spatial_dim = [7, 14, 28, 56]
        feature_dim = [768, 384, 192, 96]

        self.decoder16 = GuideDecoder(feature_dim[0], feature_dim[1], self.spatial_dim[0], 24)
        self.decoder8 = GuideDecoder(feature_dim[1], feature_dim[2], self.spatial_dim[1], 24)
        self.decoder4 = GuideDecoder(feature_dim[2], feature_dim[3], self.spatial_dim[2], 24)
        self.decoder1 = SubpixelUpsample(2, feature_dim[3], 24, 4)
        self.out = UnetOutBlock(2, in_channels=24, out_channels=1)

    @staticmethod
    def compute_cosine_similarity(features):
        normalized_features = F.normalize(features, p=2, dim=1)
        return torch.mm(normalized_features, normalized_features.t())

    @staticmethod
    def calculate_iou(mask1, mask2):
        intersection = torch.logical_and(mask1, mask2).sum().float()
        union = torch.logical_or(mask1, mask2).sum().float()
        if union == 0:
            return torch.tensor(0.0, device=mask1.device)
        return intersection / union

    @staticmethod
    def gram_matrix(y):
        c, t = y.size()
        features = y.view(c, t)
        features_t = features.transpose(0, 1)
        return features.unsqueeze(0).bmm(features_t.unsqueeze(0)).squeeze() / (c * t)

    def findcenter(self, x):
        local = torch.tensor([2279, 2354, 1996, 3802, 5500, 2425], device=x.device)
        localindex = [[] for _ in range(x.shape[0])]
        for ind in range(x.shape[0]):
            slc = x[ind]
            value = [int(i) for i in slc if i in local]
            if len(value) == 0:
                return localindex
            while len(value) != 0:
                val = value.pop()
                localindex[ind].append(int((local == val).nonzero()[0]))
        return localindex

    def dw(self, x, batch_idx=None):
        kernel_y = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=x.device).view(1, 1, 3, 3)
        kernel_x = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], device=x.device).view(1, 1, 3, 3)
        result_y = F.conv2d(x, kernel_y, padding=1)
        result_x = F.conv2d(x, kernel_x, padding=1)

        front, end, up, down = 15, 90, 35, 60
        localfe = torch.max(result_y, dim=2)[0]
        localfront = torch.max(localfe[:, :, front:70].reshape(localfe.shape[0], -1), dim=1)[1] + front
        localend = torch.max(localfe[:, :, -end:-15].reshape(localfe.shape[0], -1), dim=1)[1] + localfe.shape[2] - end
        localud = torch.max(result_x, dim=3)[0]
        localup = torch.max(localud[:, :, up:60].reshape(localud.shape[0], -1), dim=1)[1] + up
        localdown = torch.max(localud[:, :, -down:-15].reshape(localud.shape[0], -1), dim=1)[1] + localud.shape[2] - down

        sliced = []
        direct = []
        for i in range(localup.shape[0]):
            up_i = int(localup[i].item())
            down_i = int(localdown[i].item())
            left_i = int(localfront[i].item())
            right_i = int(localend[i].item())
            sliced.append(x[i, 0, up_i:down_i, left_i:right_i])
            direct.append([up_i, down_i, left_i, right_i])
        return sliced, direct

    def ProS(self, d, alpha_list=None):
        if alpha_list is None or len(alpha_list) == 0:
            return [d]
        d = torch.div(d, torch.max(torch.max(d, dim=1, keepdim=True)[0], dim=2, keepdim=True)[0] + 1e-5)
        pro_list = []
        for alpha in alpha_list:
            alpha = alpha.to(d.device)
            c = (torch.exp(alpha * d) - torch.exp(-alpha * d)) / (torch.exp(alpha * d) + torch.exp(-alpha * d) + 1e-5)
            pro = ((torch.exp(alpha) + torch.exp(-alpha)) / (torch.exp(alpha) - torch.exp(-alpha) + 1e-5)) * c
            pro_list.append(pro)
        return pro_list

    def Gaussian_promap(self, image, direct_i, fx, mode, guide, dx, dy):
        x = guide[2], guide[3]
        y = guide[4], guide[5]
        deltax = x[1] - x[0]
        deltay = y[1] - y[0]
        if mode == "right":
            if fx == "2":
                center = [int(deltay / 2), int(deltax / 2) + x[0]]
            elif fx == "3":
                center = [int(deltay / 4), int(deltax / 2) + x[0]]
            elif fx == "4":
                center = [int(deltay / 2) + y[0], int(deltax / 2) + x[0]]
            else:
                center = [int(deltay / 2) + y[0], int(deltax / 2) + x[0]]
        else:
            if fx == "2":
                center = [int(deltay / 2), int(deltax / 2)]
            elif fx == "3":
                center = [int(deltay / 4), int(deltax / 2)]
            elif fx == "4":
                center = [int(deltay / 2) + y[0], int(deltax / 2)]
            else:
                center = [int(deltay / 2) + y[0], int(deltax / 2)]

        xx, yy = np.meshgrid(np.arange(dy), np.arange(dx))
        d = np.sqrt((xx - center[0]) ** 2 + (yy - center[1]) ** 2)
        sigma, mu = 15, 0.2
        g = np.exp(-((d - mu) ** 2 / (2.0 * sigma**2)))
        return torch.tensor(g, dtype=torch.float32, device=image.device)

    def gen_initpromap(self, image, txtcenter, sliced, direct, alpha_list=None):
        if alpha_list is None:
            alpha_list = self.alpha_scales.to(image.device)
        num_alpha = len(alpha_list)

        initpromap = torch.zeros(len(txtcenter), num_alpha, 224, 224, device=image.device)
        for ind in range(len(sliced)):
            direct_i = direct[ind]
            sliced_i = sliced[ind]
            txtcenter_i = txtcenter[ind]
            right = []
            left = []
            mark = 0
            if len(txtcenter_i) == 0:
                x = len(sliced_i)
                y = len(sliced_i[0])
                promap = torch.zeros(1, x, y, device=image.device)
                sumpromap = torch.sum(promap, dim=0)
                promap_list = self.ProS(sumpromap.unsqueeze(0), alpha_list)
                for i, promap_item in enumerate(promap_list):
                    up_i, down_i, left_i, right_i = [int(v) for v in direct_i]
                    initpromap[ind, i, up_i:down_i, left_i:right_i] = promap_item.squeeze(0)
                continue

            for i in txtcenter_i:
                if i == 0:
                    break
                if i == 1:
                    mark = 1
                if mark:
                    right.append(i)

            mark = 0
            for i in txtcenter_i:
                if i == 0:
                    mark = 1
                if mark:
                    left.append(i)

            x = len(sliced_i)
            y = len(sliced_i[0])
            right_dict = {
                "2": [int(0.75 * x), int(0.5 * y), int(x / 2), int(x) - 1, int(0), int(y) - 1],
                "3": [int(0.75 * x), int(0.25 * y), int(x / 2), int(x) - 1, int(0), int(y / 2) - 1],
                "4": [int(0.75 * x), int(0.5 * y), int(x / 2), int(x) - 1, int(y / 4), int(3 * y / 4) - 1],
                "5": [int(0.75 * x), int(0.75 * y), int(x / 2), int(x) - 1, int(y / 2), int(y) - 1],
            }
            left_dict = {
                "2": [int(0.25 * x), int(0.5 * y), int(0), int(x / 2) - 1, int(0), int(y) - 1],
                "3": [int(0.25 * x), int(0.25 * y), int(0), int(x / 2) - 1, int(0), int(y / 2) - 1],
                "4": [int(0.25 * x), int(0.5 * y), int(0), int(x / 2) - 1, int(y / 4), int(3 * y / 4) - 1],
                "5": [int(0.25 * x), int(0.75 * y), int(0), int(x / 2) - 1, int(y / 2), int(y) - 1],
            }

            promap = []
            if (len(right) == 1 and len(left) == 1) or (len(right) == 1 and len(left) == 0) or (len(right) == 0 and len(left) == 1) or (len(right) == 0 and len(left) == 0):
                promap.append(torch.ones(x, y, device=image.device).unsqueeze(0))
            else:
                for i in range(1, len(right)):
                    if right[i] == 1:
                        continue
                    if right[i] == 2:
                        for k in [3, 4, 5]:
                            right_i = right_dict[str(k)]
                            promap.append(self.Gaussian_promap(image, direct_i, str(k), "right", right_i, x, y).unsqueeze(0))
                    else:
                        right_i = right_dict[str(right[i])]
                        promap.append(self.Gaussian_promap(image, direct_i, str(right[i]), "right", right_i, x, y).unsqueeze(0))

                for i in range(1, len(left)):
                    if left[i] in (0, 1):
                        continue
                    if left[i] == 2:
                        for k in [3, 4, 5]:
                            left_i = left_dict[str(k)]
                            promap.append(self.Gaussian_promap(image, direct_i, str(k), "left", left_i, x, y).unsqueeze(0))
                    else:
                        left_i = left_dict[str(left[i])]
                        promap.append(self.Gaussian_promap(image, direct_i, str(left[i]), "left", left_i, x, y).unsqueeze(0))

            if len(promap) == 0:
                promap.append(torch.ones(x, y, device=image.device).unsqueeze(0))

            sumpromap = torch.sum(torch.cat(promap), dim=0)
            promap_list = self.ProS(sumpromap.unsqueeze(0), alpha_list)
            up_i, down_i, left_i, right_i = [int(v) for v in direct_i]
            for i, promap_item in enumerate(promap_list):
                initpromap[ind, i, up_i:down_i, left_i:right_i] = promap_item.squeeze(0)

        return initpromap

    def forward(self, data, batch_idx=None):
        image, text = data
        sliced, direct = self.dw(image, batch_idx)
        txtcenter = self.findcenter(text["input_ids"])
        init_promap = self.gen_initpromap(image, txtcenter, sliced, direct).to(image.device)
        promap_output = torch.sum(init_promap, dim=1, keepdim=True)

        if image.shape[1] == 1:
            image = repeat(image, "b 1 h w -> b c h w", c=3)
            promap_output = repeat(promap_output, "b 1 h w -> b c h w", c=3)

        promap_output = promap_output + promap_output * image

        image_output = self.encoder(image)
        image_features = image_output["feature"]
        if len(image_features[0].shape) == 4:
            image_features = image_features[1:]
            image_features = [rearrange(item, "b c h w -> b (h w) c") for item in image_features]

        promap_features = self.encoder(promap_output)["feature"]
        if len(promap_features[0].shape) == 4:
            promap_features = promap_features[1:]
            promap_features = [rearrange(item, "b c h w -> b (h w) c") for item in promap_features]

        promap_features_gram = [[] for _ in range(len(promap_features))]
        for ind in range(len(promap_features)):
            for i in range(len(promap_features[0])):
                promap_features_gram[ind].append(self.gram_matrix(promap_features[ind][i]))

        ids = torch.zeros(image.shape[0], image.shape[0], device=image.device)
        mask = (torch.sum(init_promap, dim=1, keepdim=True) > 0.01).float()
        for i in range(len(mask)):
            for j in range(len(mask)):
                ids[i, j] = self.calculate_iou(mask[i].detach(), mask[j].detach())

        os32 = image_features[3]
        os16 = self.decoder16(os32, image_features[2], promap_features[3])
        os8 = self.decoder8(os16, image_features[1], promap_features[2])
        os4 = self.decoder4(os8, image_features[0], promap_features[1])
        os4 = rearrange(os4, "B (H W) C -> B C H W", H=self.spatial_dim[-1], W=self.spatial_dim[-1])
        os1 = self.decoder1(os4)
        logits = self.out(os1)

        return logits, promap_features_gram, ids


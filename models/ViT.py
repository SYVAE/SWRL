import os.path

import torch.nn as nn
import torch
from transformers import ViTModel
import json
import copy
from copy import deepcopy
from torch.nn.init import trunc_normal_
class SimpleScaler(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1), requires_grad=False)

    def forward(self, x):
        weight = self.weight
        x = x * weight.unsqueeze(1)

        return x


class SimpleContinualLinear(nn.Module):
    def __init__(self, embed_dim, nb_classes, feat_expand=False, with_norm=False, scale_mu=-1):
        super().__init__()

        self.embed_dim = embed_dim
        self.feat_expand = feat_expand
        self.with_norm = with_norm
        self.scale_mu = scale_mu

        if self.scale_mu > 0:
            scales = []
            scales.append(SimpleScaler())
            self.scales = nn.ModuleList(scales)
        else:
            self.scales = None

        heads = []
        single_head = []
        if with_norm:
            single_head.append(nn.LayerNorm(embed_dim))

        single_head.append(nn.Linear(embed_dim, nb_classes, bias=True))
        head = nn.Sequential(*single_head)

        heads.append(head)
        '''===the first head==='''
        self.heads = nn.ModuleList(heads)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                trunc_normal_(m.weight, std=.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def update_scale(self):
        if self.scales is None:
            return
        num_old_tasks = len(self.heads) - 1
        for t_id in range(num_old_tasks):  # update scale for old tasks
            new_scale = 1 + self.scale_mu * (num_old_tasks - t_id)
            self.scales[t_id].weight.data = torch.tensor([new_scale]).to(self.scales[t_id].weight)

    def backup(self):
        self.old_state_dict = deepcopy(self.state_dict())

    def recall(self):
        self.load_state_dict(self.old_state_dict)

    def update(self, nb_classes, freeze_old=True):
        single_head = []
        if self.with_norm:
            single_head.append(nn.LayerNorm(self.embed_dim))

        if self.scale_mu > 0:
            self.scales.append(SimpleScaler())

        _fc = nn.Linear(self.embed_dim, nb_classes, bias=True)
        trunc_normal_(_fc.weight, std=.02)
        nn.init.constant_(_fc.bias, 0)
        single_head.append(_fc)
        new_head = nn.Sequential(*single_head)

        if freeze_old:
            for p in self.heads.parameters():
                p.requires_grad = False

        self.heads.append(new_head)

    def forward(self, x):
        out = []
        for ti in range(len(self.heads)):
            fc_inp = x[ti] if self.feat_expand else x
            if self.scale_mu > 0:
                fc_inp = self.scales[ti](fc_inp)
            out.append(self.heads[ti](fc_inp))
        out = torch.cat(out, dim=1)
        return out


class ViT_B16(nn.Module):
    NAME = 'ViT_B16'
    def __init__(self, indim, hiddim, outdim, args):
        super(ViT_B16, self).__init__()
        self.image_encoder = ViTModel.from_pretrained(args.pretrained_modelpath)
        print("loading successfully....")
        with open(os.path.join(args.pretrained_modelpath,"config.json"), 'r') as f:
            config=json.load(f)
        # configurationfile=json.load('/home/sunyi/.cache/modelscope/hub/models/google/vit-base-patch16-224-in21k/config.json')
        self.class_num = outdim
        self.ln=nn.LayerNorm(config['hidden_size'])
        self.image_encoderout_dim=config['hidden_size']
        self.numtask = 0

        self.last =nn.Linear(config['hidden_size'], self.class_num)


    @property
    def feature_dim(self):
        return self.image_encoderout_dim

    def features(self, x):
        image_features = self.image_encoder(x)
        return image_features.pooler_output

    def logits(self, x):
        x = self.last(x)
        return x

    def forward(self, image,returnt='logits'):
        image_features = self.image_encoder(image)
        # print(image_features.pooler_output.shape)
        # print(image_features.last_hidden_state.shape)
        logits=self.logits(image_features.pooler_output)
        return logits

    def features_last(self, x):
        image_features = self.image_encoder(x)
        return image_features.pooler_output

    def copy(self):
        return copy.deepcopy(self)

    def freeze(self):
        for param in self.parameters():
            param.requires_grad = False
        self.eval()

        return self

    '''======SLCA============='''
    def update_fc(self, nb_classes, freeze_old=True):
        if self.last is not None:
            self.last.update(nb_classes, freeze_old=freeze_old)
        else:
            self.last = self.generate_fc(self.feature_dim, nb_classes)

    def save_old_fc(self):
        if self.old_fc is None:
            self.old_fc = copy.deepcopy(self.fc)
        else:
            self.old_fc.heads.append(copy.deepcopy(self.fc.heads[-1]))

    def generate_fc(self, in_dim, out_dim):
        fc = SimpleContinualLinear(in_dim, out_dim, with_norm=True,scale_mu=self.fc_scale_mu)

        return fc

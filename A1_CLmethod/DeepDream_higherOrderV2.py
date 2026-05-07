import warnings

import torch
import torch.nn as nn
import torch.optim as optim
import collections
import torch.cuda.amp as amp
import random
import torch
import torchvision.utils as vutils
import torch.nn.functional as F
from PIL import Image
import numpy as np
from copy import deepcopy
from A1_CLmethod.dreamutils import lr_cosine_policy, lr_policy, beta_policy, mom_cosine_policy, clip, denormalize, create_folder
import copy
from A1_CLmethod.utils.metric import accumulate_acc, AverageMeter, Timer
from A1_CLmethod.plot_2D import visualizing_landscape
import matplotlib.pyplot as plt
from tqdm import tqdm
from A1_CLmethod.Dataset_distilliation import matchloss
# from DREAM.query_strategies import RandomSampling, KMeansSampling
# from fast_pytorch_kmeans import KMeans
'''This code is modified from the work "Dreaming to Distill: Data-free Knowledge Transfer via DeepInversion" '''
# --------------------------------------------------------
# Copyright (C) 2020 NVIDIA Corporation. All rights reserved.
# Nvidia Source Code License-NC
# Official PyTorch implementation of CVPR2020 paper
# Dreaming to Distill: Data-free Knowledge Transfer via DeepInversion
# Hongxu Yin, Pavlo Molchanov, Zhizhong Li, Jose M. Alvarez, Arun Mallya, Derek
# Hoiem, Niraj K. Jha, and Jan Kautz
# --------------------------------------------------------

class DeepInversionFeatureHook():
    '''
    Implementation of the forward hook to track feature statistics and compute a loss on them.
    Will compute mean and variance, and will use l2 as a loss
    '''
    def __init__(self, module):
        self.hook = module.register_forward_hook(self.hook_fn)
        self.feature=module.running_mean.data.squeeze().detach()
        self.tempfeature=None
    def hook_fn(self, module, input, output):
        # hook co compute deepinversion's feature distribution regularization
        nch = input[0].shape[1]
        mean = input[0].mean([0, 2, 3])
        var = input[0].permute(1, 0, 2, 3).contiguous().view([nch, -1]).var(1, unbiased=False)

        # print("--------BN features")
        #forcing mean and variance to match between two distributions
        #other ways might work better, i.g. KL divergence
        r_feature = torch.norm(module.running_var.data - var, 2) + torch.norm(
            module.running_mean.data - mean, 2) + 1000 * (
                                1 - torch.nn.functional.cosine_similarity(module.running_mean.data.squeeze(),
                                                                          mean.squeeze(), dim=0))
        self.tempfeature=mean.squeeze()

        self.r_feature = r_feature
        # must have no output

    def close(self):
        self.hook.remove()



class DeepInversionFeatureHook1D():
    '''
    Implementation of the forward hook to track feature statistics and compute a loss on them.
    Will compute mean and variance, and will use l2 as a loss
    '''
    def  __init__(self, module):
        self.running_var = None
        self.running_mean = None
    def reset(self):
        self.running_var = None
        self.running_mean = None
    def init_forward_recording(self,module):
        self.hook = module.register_forward_hook(self.hook_fn)

    def init_cal_loss(self, module):
        self.hook = module.register_forward_hook(self.hook_fn_)

    def hook_fn(self, module, input, output):
        # hook co compute deepinversion's feature distribution regularization

        if input[0].dim()>2:
            nch = input[0].shape[2]
            mean = input[0].mean([0,1])
            # print(input[0].shape)

            # print("--------BN features")
            #forcing mean and variance to match between two distributions
            #other ways might work better, i.g. KL divergence
            if self.running_mean is None:
                self.running_mean = mean
            else:
                self.running_mean=0.9*self.running_mean+0.1*mean
        else:
            nch = input[0].shape[1]
            mean = input[0].mean([0])
            # print(input[0].shape)

            # print("--------BN features")
            # forcing mean and variance to match between two distributions
            # other ways might work better, i.g. KL divergence
            if self.running_mean is None:
                self.running_mean = mean
            else:
                self.running_mean = 0.9 * self.running_mean + 0.1 * mean

    def hook_fn_(self, module, input, output):
        # hook co compute deepinversion's feature distribution regularization
        if input[0].dim() > 2:
            nch = input[0].shape[2]
            mean = input[0].mean([0,1])
            # print(mean.shape)

            # print("--------BN features")
            #forcing mean and variance to match between two distributions
            #other ways might work better, i.g. KL divergence
            r_feature =  torch.norm(self.running_mean - mean, 2)+1000*(1-torch.nn.functional.cosine_similarity(self.running_mean,mean,dim=0))

            self.r_feature = r_feature
            # must have no output
        else:
            nch = input[0].shape[1]
            mean = input[0].mean([0])
            # print(mean.shape)

            # print("--------BN features")
            # forcing mean and variance to match between two distributions
            # other ways might work better, i.g. KL divergence
            r_feature = torch.norm(self.running_mean - mean, 2) + 10* (
                        1 - torch.nn.functional.cosine_similarity(self.running_mean, mean, dim=0))

            self.r_feature = r_feature
            # must have no output


    def close(self):
        self.hook.remove()


def get_image_prior_losses(inputs_jit):
    # COMPUTE total variation regularization loss
    diff1 = inputs_jit[:, :, :, :-1] - inputs_jit[:, :, :, 1:]
    diff2 = inputs_jit[:, :, :-1, :] - inputs_jit[:, :, 1:, :]
    diff3 = inputs_jit[:, :, 1:, :-1] - inputs_jit[:, :, :-1, 1:]
    diff4 = inputs_jit[:, :, :-1, :-1] - inputs_jit[:, :, 1:, 1:]

    loss_var_l2 = torch.norm(diff1) + torch.norm(diff2) + torch.norm(diff3) + torch.norm(diff4)
    loss_var_l1 = (diff1.abs() / 255.0).mean() + (diff2.abs() / 255.0).mean() + (
            diff3.abs() / 255.0).mean() + (diff4.abs() / 255.0).mean()
    loss_var_l1 = loss_var_l1 * 255.0
    return loss_var_l1, loss_var_l2



class DeepInversionClass(object):
    def __init__(self,args, bs=84,
                 use_fp16=True, net_teacher=None, path="./gen_images/",
                 final_data_path="./gen_images_final/",
                 parameters=dict(),
                 setting_id=0,
                 jitter=30,
                 criterion=None,
                 coefficients=dict(),
                 network_output_function=lambda x: x,
                 hook_for_display = None,
                 dataloader=None):
        '''
        :param bs: batch size per GPU for image generation
        :param use_fp16: use FP16 (or APEX AMP) for model inversion, uses less memory and is faster for GPUs with Tensor Cores
        :parameter net_teacher: Pytorch model to be inverted
        :param path: path where to write temporal images and data
        :param final_data_path: path to write final images into
        :param parameters: a dictionary of control parameters:
            "resolution": input image resolution, single value, assumed to be a square, 224
            "random_label" : for classification initialize target to be random values
            "start_noise" : start from noise, def True, other options are not supported at this time
            "detach_student": if computing Adaptive DI, should we detach student?
        :param setting_id: predefined settings for optimization:
            0 - will run low resolution optimization for 1k and then full resolution for 1k;
            1 - will run optimization on high resolution for 2k
            2 - will run optimization on high resolution for 20k

        :param jitter: amount of random shift applied to image at every iteration
        :param coefficients: dictionary with parameters and coefficients for optimization.
            keys:
            "r_feature" - coefficient for feature distribution regularization
            "tv_l1" - coefficient for total variation L1 loss
            "tv_l2" - coefficient for total variation L2 loss
            "l2" - l2 penalization weight
            "lr" - learning rate for optimization
            "main_loss_multiplier" - coefficient for the main loss optimization
            "adi_scale" - coefficient for Adaptive DeepInversion, competition, def =0 means no competition
        network_output_function: function to be applied to the output of the network to get the output
        hook_for_display: function to be executed at every print/save call, useful to check accuracy of verifier
        '''

        print("Deep inversion class generation")
        # for reproducibility
        torch.manual_seed(torch.cuda.current_device())
        self.args=args
        self.net_teacher = net_teacher
        self.deltamodel=deepcopy(self.net_teacher)
        if "resolution" in parameters.keys():
            self.image_resolution = parameters["resolution"]
            self.random_label = parameters["random_label"]
            self.start_noise = parameters["start_noise"]
            self.detach_student = parameters["detach_student"]
            self.do_flip = parameters["do_flip"]
            self.store_best_images = parameters["store_best_images"]
        else:
            self.image_resolution = 28
            self.random_label = False
            self.start_noise = True
            self.detach_student = False
            self.do_flip = True
            self.store_best_images = False

        self.setting_id = setting_id
        self.bs = bs  # batch size
        self.use_fp16 = use_fp16
        self.save_every = 100
        self.jitter = jitter
        self.criterion = criterion
        self.network_output_function = network_output_function
        do_clip = True

        self.known_class=None

        if "r_feature" in coefficients:
            self.bn_reg_scale = coefficients["r_feature"]
            self.first_bn_multiplier = coefficients["first_bn_multiplier"]
            self.var_scale_l1 = coefficients["tv_l1"]
            self.var_scale_l2 = coefficients["tv_l2"]
            self.l2_scale = coefficients["l2"]
            self.lr = coefficients["lr"]
            self.main_loss_multiplier = coefficients["main_loss_multiplier"]
            # self.adi_scale = coefficients["adi_scale"]
        else:
            print("Provide a dictionary with ")

        self.num_generations = 0
        self.final_data_path = final_data_path

        ## Create folders for images and logs
        prefix = path
        self.prefix = prefix

        local_rank = torch.cuda.current_device()
        # if local_rank==0:
            # create_folder(prefix)
            # create_folder(prefix + "/best_images/")
            # create_folder(self.final_data_path)
            # save images to folders
            # for m in range(1000):
            #     create_folder(self.final_data_path + "/s{:03d}".format(m))

        ## Create hooks for feature statistics
        self.loss_r_feature_layers = []

        # for module in self.net_teacher.modules():
        #     if isinstance(module, nn.BatchNorm2d):
        #         self.loss_r_feature_layers.append(DeepInversionFeatureHook(module))
        #
        #     if isinstance(module,nn.BatchNorm1d):
        #         self.loss_r_feature_layers.append(DeepInversionFeatureHook1D(module))

        self.hook_for_display = None
        if hook_for_display is not None:
            self.hook_for_display = hook_for_display


        '''defining the landscape'''
        # self.losslandscape=LandScaper(self.net_teacher,dataloader=dataloader)

        self.dataloader=dataloader
        self.initializeinput=None
        self.classnum=None

    def euclidean_dist(self,x, y):
        m, n = x.size(0), y.size(0)
        xx = torch.pow(x, 2).sum(1, keepdim=True).expand(m, n)
        yy = torch.pow(y, 2).sum(1, keepdim=True).expand(n, m).t()
        dist = xx + yy
        dist.addmm_(1, -2, x, y.t())
        dist = dist.clamp(min=1e-12).sqrt()  # for numerical stability
        return dist

    def get_images(self,taskkey,savepath=None, targets=None):
        '''number of classes'''
        classnum = self.classnum
        sample_perclass=targets.shape[0]//classnum
        targetslist=[]
        batchlist=[]
        self.net_teacher.eval()
        targets_logits=torch.randn([targets.shape[0],classnum])
        for c in range(0,classnum):
            if c==(classnum-1):
                targets[c * sample_perclass:] = torch.LongTensor([c]).to('cuda')
                targetslist.append(targets[c * sample_perclass:])
            else:
                targets[c*sample_perclass:(c+1)*sample_perclass]=torch.LongTensor([c]).to('cuda')
                targetslist.append(targets[c*sample_perclass:(c+1)*sample_perclass])

        print("get_images call")
        # self.net_teacher.eval()
        save_every = self.save_every
        best_cost = 1e4
        criterion = self.criterion

        input_channel = 3

        if self.initializeinput is None:
            inputs = torch.randn((self.bs, input_channel, self.image_resolution, self.image_resolution), requires_grad=True, device='cuda',dtype=torch.float32)
        else:
            inputs = 0.5*(torch.randn((self.bs, input_channel, self.image_resolution, self.image_resolution), device='cuda',dtype=torch.float32)+self.initializeinput.cuda())
            inputs.requires_grad=True

        iterations_per_layer=1000
        # iterations_per_layer = 200

        iteration = 0
        #2k normal resolultion, for ResNet50v1.5; Resnet50 works as well
        optimizer = optim.Adam([inputs], lr=self.lr, betas=[0.5, 0.9], eps = 1e-8)

        lr_scheduler = lr_cosine_policy(self.lr, 100, iterations_per_layer)


        losslist=[]
        for iteration_loc in tqdm(range(iterations_per_layer)):
            iteration += 1
            # learning rate scheduling
            lr_scheduler(optimizer, iteration_loc, iteration_loc)


            # apply random jitter offsets
            off1 = random.randint(-1, 1)
            off2 = random.randint(-1, 1)
            inputs_jit = torch.roll(inputs, shifts=(off1, off2), dims=(2, 3))
            # inputs_jit = inputs
            # forward pass
            optimizer.zero_grad()
            self.net_teacher.zero_grad()


            outputs =  self.net_teacher(inputs_jit) #f(w,X)
            loss=0
            t_preds = outputs[taskkey]
            t_target = targets
            # restore the loss from average
            loss += criterion(t_preds, t_target) / len(targets)

            # R_feature loss
            rescale = [self.first_bn_multiplier] + [1. for _ in range(len(self.loss_r_feature_layers)-1)]
            loss_r_feature = 0.0
            for idx, mod in enumerate(self.loss_r_feature_layers):
                if hasattr(mod, "r_feature"):
                    # print("her")
                    loss_r_feature += mod.r_feature * rescale[idx]
            # l2 loss on images
            # loss_l2 = torch.norm(inputs_jit.view(self.bs, -1), dim=1).mean()
            # loss_var_l1, loss_var_l2 = get_image_prior_losses(inputs_jit)

            loss_aux = self.bn_reg_scale * loss_r_feature

            loss = self.main_loss_multiplier * loss + loss_aux

            if iteration % save_every==0:
                try:
                    print("------------iteration {}----------".format(iteration))
                    print("total loss", loss.item())
                    print("loss_r_feature", loss_r_feature.item())
                    print("main criterion", criterion(t_preds, t_target).item())
                except:
                    warnings.warn("instance normalization")

            loss.backward()
            optimizer.step()

            if iteration % save_every==0 and (save_every > 0):
                try:
                    if savepath is None:
                        vutils.save_image(inputs,
                                          '{}/task_{}_output_{:05d}_gpu_{}.png'.format(self.prefix,taskkey,
                                                                                           iteration // save_every,
                                                                                           0),
                                          normalize=True, scale_each=True, nrow=int(10))
                    else:
                        vutils.save_image(inputs,
                                          '{}/task_{}_output_{:05d}_gpu_{}.png'.format(savepath,taskkey,
                                                                                           iteration // save_every,
                                                                                           0),
                                          normalize=True, scale_each=True, nrow=int(10))
                except:
                    print("save the dream image failed..")

        with torch.no_grad():
            outputs = self.net_teacher(inputs)  # f(w,X)
            t_preds = outputs[taskkey]
        best_inputs = inputs.data.clone()
        best_targets = t_preds.data.clone()

        return best_inputs,best_targets

    def save_images(self, images, targets,taskkey,savepath=None):
        # method to store generated images locally
        local_rank = torch.cuda.current_device()
        for id in range(images.shape[0]):
            class_id = targets[id].item()

            place_to_store = '{}/task_{}_img_s{:03d}_{:05d}_id{:03d}_gpu_{}_2.jpg'.format(savepath,
                                                                                              taskkey, class_id,
                                                                                              self.num_generations, id,
                                                                                              local_rank)

            image_np = images[id].data.cpu().numpy().transpose((1, 2, 0))
            pil_image = Image.fromarray((image_np * 255).astype(np.uint8))
            pil_image.save(place_to_store)

    def generate_batch(self,taskkey, targets=None,savepath=None):
        use_fp16 = self.use_fp16
        if use_fp16:
            targets = targets.half()
        best_inputs,best_targets=self.get_images(taskkey,savepath,targets=targets)

        return best_inputs,best_targets


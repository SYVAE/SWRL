import warnings

import torch.nn as nn
import torch.optim as optim
import collections
import random
import torch
import torchvision.utils as vutils
from PIL import Image
import numpy as np
from copy import deepcopy
from Gradient_tools.trash_.dreamutils import lr_cosine_policy, create_folder
from utils.metric import AverageMeter
from tqdm import tqdm
from Gradient_tools.trash_.Dataset_distilliation import matchloss
from fast_pytorch_kmeans import KMeans
'''This code is modified from the work "Dreaming to Distill: Data-free Knowledge Transfer via DeepInversion" '''
# --------------------------------------------------------
# Copyright (C) 2020 NVIDIA Corporation. All rights reserved.
# Nvidia Source Code License-NC
# Official PyTorch implementation of CVPR2020 paper
# Dreaming to Distill: Data-free Knowledge Transfer via DeepInversion
# Hongxu Yin, Pavlo Molchanov, Zhizhong Li, Jose M. Alvarez, Arun Mallya, Derek
# Hoiem, Niraj K. Jha, and Jan Kautz
# --------------------------------------------------------

class LandScaper():
    def __init__(self,model,dataloader):
        self.net=deepcopy(model)
        self.dataloader=dataloader
        self.criterion_fn=nn.CrossEntropyLoss()
    def calculating_landscape(self):
        direction1=self.creating_randomdirection()
        direction2=self.creating_randomdirection()
        num=20
        xcoordinates = np.linspace(-1, 1, num=num)
        ycoordinates = np.linspace(-1, 1, num=num)
        losssurface1 = np.zeros([num, num])

        old_statedict=deepcopy(self.net.state_dict())
        tmpmodel = deepcopy(self.net)
        origin_loss=0

        return direction1,direction2,xcoordinates,ycoordinates,losssurface1,origin_loss




    def calculating_loss(self,tmpmodel):
        losses=AverageMeter()
        for i, (inputs, target, task) in enumerate(self.dataloader):
            # print(task)
            with torch.no_grad():
                inputs = inputs.cuda()
                target = target.cuda()
                output = tmpmodel.forward(inputs)
                output1=self.net.forward(inputs)
                loss1=self.criterion(output, target, task)
                # loss0=self.criterion(output1, target, task)

                loss = (loss1)
            losses.update(loss, inputs.size(0))
        return losses.avg
    def criterion(self, preds, targets, tasks):
        loss = self.cross_entropy(preds, targets, tasks)
        return loss

    def cross_entropy(self, preds, targets, tasks):
        # The inputs and targets could come from single task or a mix of tasks
        # The network always makes the predictions with all its heads
        # The criterion will match the head and task to calculate the loss

        loss = 0
        lenght=0
        for t, t_preds in preds.items():
            # The index of inputs that matched specific task
            inds = [i for i in range(len(tasks)) if tasks[i] == t]
            if len(inds) > 0:
                t_preds = t_preds[inds]
                t_target = targets[inds]
                # restore the loss from average
                loss += self.criterion_fn(t_preds, t_target) * len(inds)
                lenght+=len(inds)
        # Average the total loss by the mini-batch size
        loss /= lenght

        return loss
    def set_weights_dict(self,net, direction1, direction2, alpha, beta, lr=0.1):
        """
            Overwrite the network's weights with a specified list of tensors
            or change weights along directions with a step size.
        """
        idx=-1
        for n, p in net.named_parameters():
            idx+=1
            dx = direction1[idx]
            dy = direction2[idx]
            p.data.copy_(p.data - lr * (dx * alpha + dy * beta))

    def get_random_weights(self,weights):
        """
            Produce a random direction that is a list of random Gaussian tensors
            with the same shape as the network's weights, so one direction entry per weight.
        """
        return [torch.randn(w.size()).cuda() for w in weights]

    ################################################################################
    #                        Normalization Functions
    ################################################################################
    def normalize_direction(self,direction, weights, norm='filter'):
        """
            Rescale the direction so that it has similar norm as their corresponding
            model in different levels.

            Args:
              direction: a variables of the random direction for one layer
              weights: a variable of the original model for one layer
              norm: normalization method, 'filter' | 'layer' | 'weight'
        """
        if norm == 'filter':
            # Rescale the filters (weights in group) in 'direction' so that each
            # filter has the same norm as its corresponding filter in 'weights'.
            for d, w in zip(direction, weights):
                d.mul_(w.norm() / (d.norm() + 1e-10))
        elif norm == 'layer':
            # Rescale the layer variables in the direction so that each layer has
            # the same norm as the layer variables in weights.
            direction.mul_(weights.norm() / direction.norm())
        elif norm == 'weight':
            # Rescale the entries in the direction so that each entry has the same
            # scale as the corresponding weight.
            direction.mul_(weights)
        elif norm == 'dfilter':
            # Rescale the entries in the direction so that each filter direction
            # has the unit norm.
            for d in direction:
                d.div_(d.norm() + 1e-10)
        elif norm == 'dlayer':
            # Rescale the entries in the direction so that each layer direction has
            # the unit norm.
            direction.div_(direction.norm())

    def normalize_directions_for_weights(self,direction, weights, norm='filter', ignore='biasbn'):
        """
            The normalization scales the direction entries according to the entries of weights.
        """
        assert (len(direction) == len(weights))
        for d, w in zip(direction, weights):
            if d.dim() <= 1:
                if ignore == 'biasbn':
                    d.fill_(0)  # ignore directions for weights with 1 dimension
                else:
                    d.copy_(w)  # keep directions for weights/bias that are only 1 per node
            else:
                self.normalize_direction(d, w, norm)

    def get_weights(self,net):
        """ Extract parameters from net, and return a list of tensors"""
        return [p.data for p in net.parameters()]
    def creating_randomdirection(self):

        weights = self.get_weights(self.net)  # a list of parameters.
        direction = self.get_random_weights(weights)
        self.normalize_directions_for_weights(direction, weights)

        return direction


    def plot3d(self):
        pass



class DeepInversionFeatureHook():
    '''
    Implementation of the forward hook to track feature statistics and compute a loss on them.
    Will compute mean and variance, and will use l2 as a loss
    '''
    def __init__(self, module):
        self.hook = module.register_forward_hook(self.hook_fn)

    def hook_fn(self, module, input, output):
        # hook co compute deepinversion's feature distribution regularization
        nch = input[0].shape[1]
        mean = input[0].mean([0, 2, 3])
        var = input[0].permute(1, 0, 2, 3).contiguous().view([nch, -1]).var(1, unbiased=False)

        #forcing mean and variance to match between two distributions
        #other ways might work better, i.g. KL divergence
        r_feature = torch.norm(module.running_var.data - var, 2) + torch.norm(
            module.running_mean.data - mean, 2)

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
    def __init__(self, bs=84,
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
            self.image_resolution = 224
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
        if local_rank==0:
            create_folder(prefix)
            create_folder(prefix + "/best_images/")
            create_folder(self.final_data_path)
            # save images to folders
            # for m in range(1000):
            #     create_folder(self.final_data_path + "/s{:03d}".format(m))

        ## Create hooks for feature statistics
        self.loss_r_feature_layers = []

        for module in self.net_teacher.modules():
            if isinstance(module, nn.BatchNorm2d):
                self.loss_r_feature_layers.append(DeepInversionFeatureHook(module))

        self.hook_for_display = None
        if hook_for_display is not None:
            self.hook_for_display = hook_for_display


        '''defining the landscape'''
        self.losslandscape=LandScaper(self.net_teacher,dataloader=dataloader)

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

    def query(self, c, n,embeddings):
        kmeans = KMeans(n_clusters=n, mode='euclidean', verbose=1)
        labels = kmeans.fit_predict(embeddings)
        centers = kmeans.centroids
        dist_matrix = self.euclidean_dist(centers, embeddings)
        q_idxs = torch.argmin(dist_matrix, dim=1)
        return q_idxs

    def query_match_sample(self, c, n):
        unlabeled_idxs, unlabeled_data = self.dataset.get_class_data(c)
        embeddings = self.get_embeddings(unlabeled_data)
        kmeans = KMeans(n_clusters=n, mode='euclidean')
        labels = kmeans.fit_predict(embeddings)
        centers = kmeans.centroids
        dist_matrix = self.euclidean_dist(centers, embeddings)
        q_idxs = unlabeled_idxs[torch.argmin(dist_matrix, dim=1)]
        return q_idxs

    def get_images(self,taskkey,savepath=None, targets=None):
        '''number of classes'''

        # classnum=10
        classnum = self.classnum
        sample_perclass=targets.shape[0]//classnum
        targets_logits=0.1*(torch.randn([targets.shape[0],classnum])-0.5)
        targetslist=[]
        batchlist=[]
        self.net_teacher.eval()
        for c in range(0,classnum):
            if c==(classnum-1):
                targets_logits[c * sample_perclass:,c] += 1
                targetslist.append(targets_logits[c * sample_perclass:])
            else:
                targets_logits[c*sample_perclass:(c+1)*sample_perclass,c]+= 1
                targetslist.append(targets_logits[c*sample_perclass:(c+1)*sample_perclass])

        targets_logits = targets_logits.cuda()
        ######selecting the centersamples of the model representations
        realimg_representationlist = []
        realimg_list=[]
        for c in range(0,classnum):
            realimg_representationlist.append([])
            realimg_list.append([])



        print("get_images call")
        # self.net_teacher.eval()
        save_every = self.save_every
        best_cost = 1e4
        criterion = self.criterion
        if self.initializeinput is None:
            inputs = torch.randn((self.bs, 3, self.image_resolution, self.image_resolution), requires_grad=True, device='cuda',dtype=torch.float32)
        else:
            inputs=self.initializeinput.cuda()
            inputs.requires_grad=True

        iterations_per_layer=2000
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
            t_preds =torch.log_softmax(outputs[taskkey],dim=1)
            t_target = torch.softmax(targets_logits,dim=1)
            # restore the loss from average
            # loss += criterion(t_preds, t_target) /len(targets)
            loss += torch.nn.functional.kl_div(t_preds,t_target)
            # R_feature loss
            rescale = [self.first_bn_multiplier] + [1. for _ in range(len(self.loss_r_feature_layers)-1)]
            loss_r_feature = sum([mod.r_feature * rescale[idx] for (idx, mod) in enumerate(self.loss_r_feature_layers)])

            # l2 loss on images
            loss_l2 = torch.norm(inputs_jit.view(self.bs, -1), dim=1).mean()
            loss_aux = self.bn_reg_scale * loss_r_feature + self.l2_scale * loss_l2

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

        # best_inputs_ = denormalize(deepcopy(best_inputs))
        # self.save_images(best_inputs_, targets,taskkey,savepath)
        # to reduce memory consumption by states of the optimizer we deallocate memory
        optimizer.state = collections.defaultdict(dict)
        # plt.figure(22)
        # plt.clf()
        # plt.figure(22)
        # plt.clf()
        # maxiteration=200
        # maxiteration =0
        maxiteration=0
        losslist = []
        similaritylosslist=[]
        optimizer = optim.Adam([inputs], lr=self.lr, betas=[0.5, 0.9], eps = 1e-8)
        scheduler=torch.optim.lr_scheduler.MultiStepLR(optimizer,[int(0.5*maxiteration),int(0.75*maxiteration)],gamma=0.1,last_epoch=-1)
        Interpolate_Num=5
        # Interval=len(self.dataloader)//Interpolate_Num


        ####obtaining the dataloader---mini-batch which have the same label distribution of targets
        '''classnum'''


        for iteration in range(0,maxiteration):
            with torch.no_grad():
                lossavg=AverageMeter()
                losssimilarityavg=AverageMeter()
            #     direction1, direction2, _, _, _, _ = self.losslandscape.calculating_landscape()
            #
            #
            #     xcoordinates = np.linspace(-1, 1, num=Interpolate_Num)
            # for traj_index in range(0,Interpolate_Num):
            #     with torch.no_grad():
            #         alpha = xcoordinates[traj_index]
            #         self.deltamodel.load_state_dict(self.net_teacher.state_dict())
            #         self.losslandscape.set_weights_dict(self.deltamodel, direction1, direction2, alpha ,beta=0,lr=1)
            #         self.deltamodel.train()

                # for _ in range(0,5):
            inputs_ = batch_img.cuda()
            off1 = random.randint(-1, 1)
            off2 = random.randint(-1, 1)
            inputs_jit = torch.roll(inputs, shifts=(off1, off2), dims=(2, 3))

            optimizer.zero_grad()
            self.net_teacher.zero_grad()

            outputs = self.net_teacher(inputs_jit)  # f(w,X)
            t_preds = outputs[taskkey]

            loss = 0
            '''dream 2023/0708'''
            # if iteration>=(0.5*maxiteration):
            #     dream_representation = t_preds
            #     for cc in range(0, classnum):
            #         with torch.no_grad():
            #             U, s, Vh = torch.svd(realimg_representationlist[cc], some=False)
            #         if cc == (classnum - 1):
            #             U_dream, s_dream, Vh_dream = torch.svd(dream_representation[cc * sample_perclass:],
            #                                                    some=False)
            #         else:
            #             U_dream, s_dream, Vh_dream = torch.svd(
            #                 dream_representation[cc * sample_perclass:(cc + 1) * sample_perclass], some=False)
            #
            #         similarity1 = torch.sum(Vh.mul(Vh_dream), dim=0)
            #         # if cc==0:
            #         #     print(similarity1)
            #
            #         loss+=(1-similarity1[:2]).sum()

            loss += criterion(t_preds, targets) / len(targets)
            rescale = [self.first_bn_multiplier] + [1. for _ in range(len(self.loss_r_feature_layers) - 1)]
            loss_r_feature = sum(
                [mod.r_feature * rescale[idx] for (idx, mod) in enumerate(self.loss_r_feature_layers)])

            loss_l2 = torch.norm(inputs_jit.view(self.bs, -1), dim=1).mean()

            loss_aux = self.bn_reg_scale * loss_r_feature + self.l2_scale * loss_l2

            loss = self.main_loss_multiplier * loss + loss_aux

            matchlossv=matchloss(inputs_, inputs_jit, targets, targets, self.deltamodel, taskkey)

            loss+=1*matchlossv
            loss.backward()
            # print(inputs.grad.norm())
            optimizer.step()
            # print(torch.sum(abs(oldinputs_jit - inputs_jit)))
            lossavg.update(matchlossv.detach().cpu().numpy())
            # if iteration >= (0.5 * maxiteration):
                # losssimilarityavg.update((1-similarity1[:2]).sum().detach().cpu().numpy())
            # print(similarity1)
            scheduler.step()
            # plt.figure(2)
            # plt.clf()
            # if len(losslist) > 100:
            #     plt.plot(range(0, 100), np.stack(losslist)[-100:],
            #              linestyle='-.', linewidth=1, color='gray', label="beforefusion")
            # else:
            #     plt.plot(range(0, len(losslist)), np.stack(losslist),
            #              linestyle='-.', linewidth=1, color='gray', label="beforefusion")
            # plt.pause(0.01)
            #
            # plt.figure(3)
            # plt.clf()
            # plt.title("similarityloss")
            # if len(similaritylosslist) > 100:
            #     plt.plot(range(0, 100), np.stack(similaritylosslist)[-100:],
            #              linestyle='-.', linewidth=1, color='gray', label="beforefusion")
            # else:
            #     plt.plot(range(0, len(similaritylosslist)), np.stack(similaritylosslist),
            #              linestyle='-.', linewidth=1, color='gray', label="beforefusion")
            # plt.pause(0.01)
            # plt.savefig("similarityloss")
            if iteration % 10==0 and (10 > 0):

                if savepath is None:
                    vutils.save_image(inputs,
                                      '{}/gradmatchtask_{}_output_{:05d}_gpu_{}.png'.format(self.prefix,taskkey,
                                                                                       iteration // 10,
                                                                                       0),
                                      normalize=True, scale_each=True, nrow=int(10))
                else:
                    vutils.save_image(inputs,
                                      '{}/gradmatchtask_{}_output_{:05d}_gpu_{}.png'.format(savepath,taskkey,
                                                                                       iteration // 10,
                                                                                       0),
                                      normalize=True, scale_each=True, nrow=int(10))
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
            if savepath is None:
                place_to_store = '{}/task_{}_img_s{:03d}_{:05d}_id{:03d}_gpu_{}_2.jpg'.format(self.final_data_path,taskkey, class_id,
                                                                                          self.num_generations, id,
                                                                                          local_rank)
            else:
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


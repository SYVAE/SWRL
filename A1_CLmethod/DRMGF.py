import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import pdb
import numpy as np
import copy
import random
import time
from copy import deepcopy
import matplotlib.pyplot as plt
from einops import rearrange
from A1_CLmethod.Train_utils import AverageMeter
from A1_CLmethod.Sparse_conv_v2 import *
from scipy.optimize import minimize, Bounds, minimize_scalar
from tqdm import tqdm
# from G0_Gradient_tools.Binary_step import Differentiable_step
from A1_CLmethod.CommonConfig import Dataprocess_cfg as cfg
import warnings
'''metaGrad'''
'''2022.10.15'''
EPS=1e-20
class one_weigth_module(nn.Module):
    def __init__(self, Dim1,Dim2, require_grad,magnitude=None):
        super(one_weigth_module, self).__init__()
        if magnitude is not None:
            self.w = nn.Parameter(data=torch.ones([Dim1,Dim2], dtype=torch.float)*(magnitude), requires_grad=require_grad)
        else:
            self.w = nn.Parameter(data=torch.ones([Dim1, Dim2], dtype=torch.float),requires_grad=require_grad)

class one_weigth_module_1dim(nn.Module):
    def __init__(self, Dim1, require_grad,magnitude=None):
        super(one_weigth_module_1dim, self).__init__()
        if magnitude is not None:
            self.w = nn.Parameter(data=torch.ones([Dim1], dtype=torch.float)*(magnitude), requires_grad=require_grad)
        else:
            self.w = nn.Parameter(data=torch.ones([Dim1], dtype=torch.float),requires_grad=require_grad)

class zero_weigth_module(nn.Module):
    def __init__(self, Dim1,Dim2, require_grad):
        super(zero_weigth_module, self).__init__()

        self.w = nn.Parameter(data=torch.zeros([Dim1, Dim2], dtype=torch.float),requires_grad=require_grad)


class no_weigth_module(nn.Module):
    def __init__(self, Dim1,Dim2, require_grad):
        super(no_weigth_module, self).__init__()
        self.w = None
        self.threshold=None
        self.K = None
        self.alpha = None
        self.beta = None




def get_num_gen(gen):
    return sum(1 for x in gen)


def is_leaf(model):
    return get_num_gen(model.children()) == 0


def get_layer_info(layer):
    layer_str = str(layer)
    type_name = layer_str[:layer_str.find('(')].strip()
    return type_name
def should_measure(x):
    return is_leaf(x)


conv_deconvidlist=[]#0 sparseconv 1 sparsedeconv -1 conv
def modify_forward(model):
    for child in model.children():
        if should_measure(child):
            def new_forward(m):
                if isinstance(m,nn.Conv2d):
                    def lambda_forward(x):
                        conv_deconvidlist.append(-1)
                        return m.old_forward(x)
                elif isinstance(m, SparseConv):
                    def lambda_forward(x):
                        conv_deconvidlist.append(0)
                        return m.old_forward(x)
                elif isinstance(m, SparseTransPoseConv):
                    def lambda_forward(x):
                        conv_deconvidlist.append(1)
                        return m.old_forward(x)
                else:
                    def lambda_forward(x):
                        return m.old_forward(x)
                return lambda_forward
            child.old_forward = child.forward
            child.forward = new_forward(child)
        else:
            modify_forward(child)

def restore_forward(model):
    for child in model.children():
        # leaf node
        if is_leaf(child) and hasattr(child, 'old_forward'):
            child.forward = child.old_forward
            child.old_forward = None
        else:
            restore_forward(child)


class Meta_fusion_weights(nn.Module):
    def __init__(self, oldmodel, SCALINGvalue, depth,SCALING=False,Markov=False):
        global max_channel, Replacing
        '''The output depth'''
        super(Meta_fusion_weights, self).__init__()
        self.Nodes_weights = []

        from collections import OrderedDict
        self.forwardlist = OrderedDict()  # recording the forward connected weights
        self.gradlist = OrderedDict()  # record
        self.convbnlist = OrderedDict()

        '''---------------------------sy------------------------------'''
        model = deepcopy(oldmodel)
        model.eval()

        '''---------Modification of models---------------------------------'''
        try:
            data = torch.autograd.Variable(
                torch.zeros(2, cfg.channel, cfg.imgSize[0], cfg.imgSize[1])).to(model.device)
        except:
            data = torch.autograd.Variable(
                torch.zeros(2,cfg.channel, cfg.imgSize[0],
                            cfg.imgSize[1])).cuda()  # compatible with the dataparallel
        output = model(data)

        if Markov:
            print("Markov training")
            l = 0
            for d in range(0, depth + 1):
                l += output[str(d + 1)].sum()
        else:
            l = output[str(depth + 1)].sum()
        # l = output.sum()
        '''-------------------Modification of models------------------------'''
        l.backward()
        namelist=[]
        for n, p in model.named_parameters():
            if p.dim()==1:
                namelist.append(n)
                # if n=="module.layers.0.layers.1.weight":
                #     pass
        ###BN layer
        for n in model.state_dict().keys():
            if n.__contains__("running_var") or n.__contains__("running_mean"):
                continue

            if n.__contains__("num_batches_tracked"):
                running_varname=n.replace("num_batches_tracked","running_var")
                running_meanname=n.replace("num_batches_tracked","running_mean")
                p=model.state_dict()[running_varname]
                num_batches_tracked = model.state_dict()[n]
                if num_batches_tracked > 0:
                    self.gradlist[n] = 1
                    self.gradlist[running_varname]=1
                    self.gradlist[running_meanname]=1


        for n, p in model.named_parameters():
            # print(n)
            # if n == "module.layers.0.layers.1.weight":
            #     pass
            if p.grad is not None:
                name = n.replace('.', '#')
                if p.dim() == 4:  # convweight [Output channel, Input channel,K,K]
                    tmp=p.view(p.shape[0],p.shape[1],-1)
                    norm=torch.norm(tmp,dim=-1).cpu()
                    if SCALING:
                        self.add_module(name,
                                        one_weigth_module(p.shape[0], p.shape[1], require_grad=True,
                                                       magnitude=SCALINGvalue))
                    else:
                        self.add_module(name, one_weigth_module(p.shape[0], p.shape[1], require_grad=True,
                                                                magnitude=norm))  # outputchannel*input_channel==the total number of connections                    self.gradlist[n] = 1
                    self.forwardlist[n]=1
                    self.gradlist[n] = 1
                elif p.dim()==2:
                    tmp = p.view(p.shape[0], p.shape[1])
                    norm = abs(tmp).cpu()
                    if SCALING:
                        self.add_module(name,
                                        one_weigth_module(p.shape[0], p.shape[1], require_grad=True,
                                                          magnitude=SCALINGvalue))
                    else:
                        self.add_module(name, one_weigth_module(p.shape[0], p.shape[1],magnitude=norm, require_grad=True))  # outputchannel*input_channel==the total number of connections                    self.gradlist[n] = 1
                    self.forwardlist[n] = 1
                    self.gradlist[n] = 1
                elif p.dim() == 1:  # bias
                    self.gradlist[n] = 1
                    tmp = p.view(p.shape[0])
                    norm = abs(tmp).cpu()
                    if SCALING:
                        self.add_module(name,
                                        one_weigth_module_1dim(p.shape[0], require_grad=True,
                                                          magnitude=SCALINGvalue))
                    else:
                        self.add_module(name, one_weigth_module_1dim(p.shape[0],magnitude=norm,
                                                                require_grad=True))  # outputchannel*input_channel==the total number of connections                    self.gradlist[n] = 1

            # else:
            #     name = n.replace('.', '#')
            #     if p.dim() == 4:  # convweight [Output channel, Input channel,K,K]
            #         self.add_module(name, no_weigth_module(p.shape[0], p.shape[1],require_grad=False))  # outputchannel*input_channel==the total number of connections
            #         self.forwardlist[n] = 1

class Meta_fusion_weights_list(nn.Module):
    def __init__(self, model, tasknum, SCALINGvalue):
        super(Meta_fusion_weights_list, self).__init__()
        self.weightlist = nn.ModuleList()
        self.scalinglist = nn.ModuleList()
        from collections import OrderedDict
        self.totalsharedlist = OrderedDict()
        self.lrnlist = nn.ModuleList()

        self.tasknum = tasknum
        assert tasknum==1

        self.weightlist.append(Meta_fusion_weights(model,  depth=0,SCALINGvalue=0))
        self.scalinglist.append(Meta_fusion_weights(model, SCALINGvalue,depth=0, SCALING=True))

        for i in range(0, self.tasknum):
            self.register_buffer("lossweight_{}".format(i), torch.tensor(1.0))

        self.paramslist = OrderedDict()
        self.namelist = []
        self.dimlist = []

        self.full_size_forwardstructure_4D = []
        self.full_size_forwardstructure = []
        self.no_sharedparalist=[]
        '''finding unused parameters-4d'''
        try:
            data = torch.autograd.Variable(
                torch.zeros(2, 3, cfg.imgSize[0], cfg.imgSize[1])).to(model.device)
        except:
            data = torch.autograd.Variable(
                torch.zeros(2, 3, cfg.imgSize[0],
                            cfg.imgSize[1])).cuda()  # compatible with the dataparallel
        tmpmodel = deepcopy(model)
        tmpmodel.eval()
        out = tmpmodel(data)
        l = out.sum()
        l.backward()
        for name, p in tmpmodel.named_parameters():
            if p.dim() == 4 and p.grad is None:
                warnings.warn("parameter:{} is unused".format(name))

        for name, p in tmpmodel.named_parameters():
            if p.dim() == 4:
                # print(name)
                self.full_size_forwardstructure_4D.append(name)

            self.full_size_forwardstructure.append(name)

        print("___lenof4D:{}".format(len(self.full_size_forwardstructure_4D)))

        modify_forward(tmpmodel)
        tmpmodel.forward(data)
        tmpmodel.zero_grad()
        self.conv_deconvlist = conv_deconvidlist

        for name, p in model.named_parameters():
            self.paramslist[name] = p.dim()
            self.namelist.append(name)
            self.dimlist.append(p.dim())



class MetaGrad():
    global mode
    def __init__(self, optimizer, temperature, tasknum, criterion, meta_Optimizer, inneriteration, args,model,weightmodel,fusionoptimizer=None,
                 reduction='mean'):
        self._optim, self._reduction = optimizer, reduction
        print("metaGF: modified by sy...")
        time.sleep(1)
        self.temperature = 10
        self.tasknum = tasknum
        self.criterion = criterion
        self.meta_weightOPtmizer = meta_Optimizer
        if fusionoptimizer is not None:
            self.FusionOptimizer=fusionoptimizer
        else:
            self.FusionOptimizer = meta_Optimizer
        self.tau = 0.01
        self.inner_iteration = inneriteration
        self.args = args
        self.eps=1e-30

        self.sharednamelist=[]
        self.sharedname_forwardlist = []
        for name, p in model.named_parameters():
            shared = 0
            forward_shared = 0
            for idx in range(0, self.tasknum):
                if not weightmodel.module.weightlist[idx].gradlist.__contains__(name):
                    continue
                shared += 1

            if shared > 1:
                self.sharednamelist.append(name)

            if p.dim() == 1:
                for idx in range(0, self.tasknum):
                    if not weightmodel.module.weightlist[idx].forwardlist.__contains__(name):
                        continue
                    forward_shared += 1

                if forward_shared > 1:
                    self.sharedname_forwardlist.append(name)

        return

    @property
    def optimizer(self):
        return self._optim

    def zero_grad(self):
        '''
        clear the gradient of the parameters
        '''
        self._optim.zero_grad(set_to_none=True)
        return self._optim.zero_grad()

    def step(self):
        '''
        update the parameters with the gradient
        '''

        return self._optim.step()

    def pc_backward(self, modelist, oldmodel, weightmodel, dataloader, globalepoch):
        '''
        calculate the gradient of the parameters

        input:
        - objectives: a list of objectives
        '''
        global mode
        Grad_Dictlist = self._pack_grad(modelist, oldmodel, weightmodel)
        ##fusing BN
        self.fusing_bn_new(oldmodel, weightmodel, modelist)
        print('>>>>adapting')
        final_state = self.adapt_model(oldmodel, weightmodel,Grad_Dictlist, dataloader, globalepoch)

        # for n,p in weight_model_residual.named_parameters():
        #     if p.requires_grad:
        #         print("n:{}, delta:{}".format(n,torch.sum(abs(p.data-old_weightmodel.state_dict()[n]))))
        del Grad_Dictlist,modelist
        return final_state

    def _pack_grad(self, modelist, oldmodel, weightmodel):
        '''
        pack the gradient of the parameters of the network for each objective

        output:
        - grad: a list of the gradient of the parameters
        - shape: a list of the shape of the parameters
        - has_grad: a list of mask represent whether the parameter has gradient
        '''
        Grad_Dictlist = []
        for idx in range(0, len(modelist)):
            tmpmodel = modelist[idx]
            Grad_Dict = self._retrieve_grad(tmpmodel, oldmodel, idx, weightmodel)
            Grad_Dictlist.append(Grad_Dict)
        return Grad_Dictlist


    def expand(self, w, grad):
        if grad.dim()>=2:
            outc,inc=w.size()
            if grad.dim() == 2:
                pass
            elif grad.dim() == 4:
                w = w.view(outc, inc, 1, 1)
            w_expand = w.expand_as(grad)
        else:
            w_expand=w.squeeze()
        return w_expand

    def adapt_model(self, model, weightmodel, Grad_Dictlist, dataloader, epoch):
        # switch to train mode
        loss = AverageMeter()
        self.FusionOptimizer.zero_grad()

        losses = AverageMeter()
        top1, top5 = [], []
        for i in range(self.args.nBlocks):
            top1.append(AverageMeter())
            top5.append(AverageMeter())

        with torch.no_grad():
            self.updating_noshared_parameters(model, weightmodel, Grad_Dictlist)

        #########################disabling shared parameters and enabling the updating of #########################


        ###########################################################################################################

        for innerepoch in range(0,1):
            for i, (input, target) in enumerate(dataloader):

                metaGF_dict = self.meta_fusingGradigent(model, weightmodel, Grad_Dictlist, ifdifupdating=True)

                input_var = torch.autograd.Variable(input).cuda()
                target_var = torch.autograd.Variable(target).cuda()
                output, _ = model(input_var, metaGF_dict)
                if not isinstance(output, list):
                    output = [output]
                losslist = []
                tmploss = 0.0

                if not self.args.usingsdn:
                    for idx in range(len(output)):
                        clcloss=self.criterion(output[idx], target_var)
                        tmploss = tmploss +  clcloss
                        losslist.append(clcloss)
                else:
                    max_coeffs = np.array([0.15, 0.3, 0.45, 0.6, 0.75, 0.9])  # max tau_i --- C_i values
                    cur_coeffs = 0.01 + epoch * (
                                max_coeffs / self.args.epochs)  # to calculate the tau at the currect epoch
                    cur_coeffs = np.minimum(max_coeffs, cur_coeffs)

                    losslist = []
                    tmploss = 0.0
                    for idx in range(len(output)):
                        if idx <= len(output) - 2:
                            tmploss = tmploss + float(cur_coeffs[idx]) * self.criterion(output[idx], target_var)
                        else:
                            tmploss = tmploss + self.criterion(output[idx], target_var)
                        losslist.append(self.criterion(output[idx], target_var))

                self.FusionOptimizer.zero_grad(set_to_none=True)
                tmploss.backward()

                # for n,p in weightmodel.named_parameters():
                #     if p.grad is not None:
                #         print(p.grad)
                self.FusionOptimizer.step()
                self.FusionOptimizer.zero_grad(set_to_none=True)
                model.zero_grad(set_to_none=True)

                # loss.update(tmploss.detach())
                # losses.update(tmploss.detach().cpu())

                # for j in range(len(output)):
                #     err1, err5 = accuracy(output[j].data, target.cuda(), topk=(1, 5))
                #     top1[j].update(err1.item(), input.size(0))
                #     top5[j].update(err5.item(), input.size(0))
                # if i % 10 == 0:
                #     print('Epoch(adapt):{0}',
                #           'Loss {loss.val:.4f}\t'
                #           'Err@1 {top1.val:.4f}\t'
                #           'Err@5 {top5.val:.4f}'.format(epoch, loss=losses, top1=top1[-1], top5=top5[-1]))


        with torch.no_grad():
            # oldmodel=deepcopy(model)
            self.meta_fusingGradigent(model, weightmodel, Grad_Dictlist, ifdifupdating=False)

        # self.traning_task_head_independently(model, dataloader, epoch)
            # for n,p in model.named_parameters():
            #     print(n)
            #     print(p.shape)
            #     print(p.norm()-oldmodel.state_dict()[n].norm())
            # final_state=deepcopy(model.state_dict())
        return None


    def traning_task_head_independently(self,model,dataloader,epoch):

        #1. disabling the updating of shared-parameters
        for n,p in model.named_parameters():
            if n in self.sharednamelist:
                p.requires_grad=False
        ################################################

        for i, (input, target) in enumerate(dataloader):
            input_var = torch.autograd.Variable(input).cuda()
            target_var = torch.autograd.Variable(target).cuda()
            output, _ = model(input_var)
            if not isinstance(output, list):
                output = [output]
            losslist = []
            tmploss = 0.0

            if not self.args.usingsdn:
                for idx in range(len(output)):
                    clcloss = self.criterion(output[idx], target_var)
                    tmploss = tmploss + clcloss
                    losslist.append(clcloss)
            else:
                max_coeffs = np.array([0.15, 0.3, 0.45, 0.6, 0.75, 0.9])  # max tau_i --- C_i values
                cur_coeffs = 0.01 + epoch * (
                        max_coeffs / self.args.epochs)  # to calculate the tau at the currect epoch
                cur_coeffs = np.minimum(max_coeffs, cur_coeffs)

                losslist = []
                tmploss = 0.0
                for idx in range(len(output)):
                    if idx <= len(output) - 2:
                        tmploss = tmploss + float(cur_coeffs[idx]) * self.criterion(output[idx], target_var)
                    else:
                        tmploss = tmploss + self.criterion(output[idx], target_var)
                    losslist.append(self.criterion(output[idx], target_var))

            self._optim.zero_grad(set_to_none=True)
            tmploss.backward()

            # for n,p in model.named_parameters():
            #     if p.grad is not None:
            #         print(p.grad.norm())
            self._optim.step()
            self._optim.zero_grad(set_to_none=True)

        # 1. disabling the updating of shared-parameters
        for n,p in model.named_parameters():
            if n in self.sharednamelist:
                p.requires_grad=True
        ################################################



    def fusing_bn(self, model, weightmodel,modellist):
        with torch.no_grad():

            for name in model.state_dict():
                if not name.__contains__("running_var"):
                    continue
                running_varname = name
                running_meanname = name.replace("running_var", "running_mean")
                weightname = name.replace("running_var", "weight")

                varlist = []
                meanlist = []
                weightsum = 0

                for idx in range(0, self.tasknum):
                    if not weightmodel.module.weightlist[idx].gradlist.__contains__(weightname):
                        continue
                    tmpconnection = torch.abs(
                        getattr(weightmodel.module.weightlist[idx], weightname.replace(".", "#")).w).squeeze()
                    weightsum += tmpconnection

                for idx in range(0, self.tasknum):
                    if not weightmodel.module.weightlist[idx].gradlist.__contains__(weightname):
                        continue
                    tmpconnection = torch.abs(
                        getattr(weightmodel.module.weightlist[idx], weightname.replace(".", "#")).w).squeeze()
                    var = tmpconnection * modellist[idx][running_varname] / weightsum
                    mean = tmpconnection * modellist[idx][running_meanname] / weightsum
                    varlist.append(var)
                    meanlist.append(mean)

                mean_var = torch.mean(torch.stack(varlist), dim=0)
                mean_mean = torch.mean(torch.stack(meanlist), dim=0)
                model.state_dict()[running_varname].copy_(mean_var)
                model.state_dict()[running_meanname].copy_(mean_mean)

    def fusing_bn_new(self, model, weightmodel, modellist):
        with torch.no_grad():

            for name in model.state_dict():
                if not name.__contains__("running_var"):
                    continue
                running_varname = name
                running_meanname = name.replace("running_var", "running_mean")
                weightname = running_varname.replace("running_var", "weight")

                varlist = []
                meanlist = []
                weightsum = 0

                for idx in range(0, self.tasknum):
                    if not weightmodel.module.weightlist[idx].gradlist.__contains__(weightname):
                        continue

                    tmpconnection = torch.abs(
                        getattr(weightmodel.module.weightlist[idx], weightname.replace(".", "#")).w)
                    tmpconnection = tmpconnection / (torch.sum(tmpconnection, dim=1, keepdim=True) + 1e-10).pow(1)
                    weightsum += tmpconnection.squeeze()

                for idx in range(0, self.tasknum):
                    if not weightmodel.module.weightlist[idx].gradlist.__contains__(weightname):
                        continue
                    tmpconnection = torch.abs(
                        getattr(weightmodel.module.weightlist[idx], weightname.replace(".", "#")).w)
                    tmpconnection = tmpconnection / ( torch.sum(tmpconnection, dim=1, keepdim=True) + 1e-10).pow(1)
                    tmpconnection=tmpconnection.squeeze()

                    var = tmpconnection * (modellist[idx][running_varname]+modellist[idx][running_meanname]**2) / weightsum
                    mean = tmpconnection * modellist[idx][running_meanname] / weightsum
                    varlist.append(var)
                    meanlist.append(mean)

                mean_mean = torch.sum(torch.stack(meanlist), dim=0)
                mean_var = torch.sum(torch.stack(varlist), dim=0)-mean_mean**2 ##E(var)=E(var+u**2)-(E(u))**2
                model.state_dict()[running_varname].copy_(mean_var)
                model.state_dict()[running_meanname].copy_(mean_mean)

    def updating_noshared_parameters(self, model, weightmodel, Grad_Dictlist):
        for name, p in model.named_parameters():
            if name not in self.sharednamelist:  # task specific
                with torch.no_grad():
                    for idx in range(0, self.tasknum):
                        if not weightmodel.module.weightlist[idx].gradlist.__contains__(name):
                            continue

                        p.data = p.data + Grad_Dictlist[idx][name]
            else:
                if p.dim() == 4:
                    pass
                elif p.dim() == 1:
                    #
                    if name not in self.sharedname_forwardlist:  # shared bias
                        with torch.no_grad():
                            biaslist = []
                            for idx in range(0, self.tasknum):
                                if not weightmodel.module.weightlist[idx].gradlist.__contains__(name):
                                    continue
                                biaslist.append(Grad_Dictlist[idx][name])

                            p.data = p.data + torch.mean(torch.stack(biaslist), dim=0)
                    else:
                        pass

    def meta_fusingGradigent(self, model, weightmodel, Grad_Dictlist, ifdifupdating=True):
        '''metaupdating now'''
        from collections import OrderedDict
        metaGF_dict = OrderedDict()
        for name, p in model.named_parameters():
            weight_sum=0
            if name not in self.sharednamelist: #task specific
               continue
            else:
                if p.dim() == 4:
                    for idx in range(0, self.tasknum):
                        if not weightmodel.module.weightlist[idx].gradlist.__contains__(name):
                            continue
                        tmpweight = getattr(weightmodel.module.weightlist[idx], name.replace(".", "#")).w
                        if tmpweight is None:
                            continue
                        # tmpconnection = torch.abs(tmpweight)*torch.abs(getattr(weightmodel.module.scalinglist[idx], name.replace(".", "#")).w)

                        tmpconnection = torch.abs(tmpweight)
                        w_ = tmpconnection
                        # w_expand = self.expand(w_ / (torch.sum(w_, dim=1, keepdim=True) + 1e-10).pow(1), p)
                        w_expand = self.expand((w_ / (torch.sum(w_, dim=1, keepdim=True) + 1e-10).pow(1)) * torch.abs(
                            getattr(weightmodel.module.scalinglist[idx], name.replace(".", "#")).w), p)

                        adjusted_p = w_expand * Grad_Dictlist[idx][
                            name]  # reallocating the imortance channel for each exit

                        if metaGF_dict.__contains__(name):
                            metaGF_dict[name] = metaGF_dict[name] + adjusted_p
                            weight_sum = weight_sum + w_expand
                        else:
                            metaGF_dict[name] = adjusted_p
                            weight_sum = w_expand

                    '''calculating average'''
                    metaGF_dict[name] = p.data + metaGF_dict[name] / (weight_sum + EPS)

                elif p.dim() == 1:
                    #
                    if name not in self.sharedname_forwardlist:  # shared bias
                        with torch.no_grad():
                            continue
                    else:
                        for idx in range(0, self.tasknum):
                            if not weightmodel.module.weightlist[idx].gradlist.__contains__(name):
                                continue
                            tmpweight = getattr(weightmodel.module.weightlist[idx], name.replace(".", "#")).w

                            if tmpweight is None:
                                continue

                            tmpconnection =torch.ones_like(Grad_Dictlist[idx][name]).cuda()
                            w_ = tmpconnection
                            adjusted_p = w_ * Grad_Dictlist[idx][name]  # reallocating the imortance channel for each exit

                            if metaGF_dict.__contains__(name):
                                metaGF_dict[name] = metaGF_dict[name] + adjusted_p
                                weight_sum = weight_sum + w_
                            else:
                                metaGF_dict[name] = adjusted_p
                                weight_sum = w_

                        '''calculating average'''
                        with torch.no_grad():
                            metaGF_dict[name] = p.data + metaGF_dict[name] / (weight_sum + EPS)

        if ifdifupdating:
            return metaGF_dict
        else:
            for name, p in model.named_parameters():
                if metaGF_dict.__contains__(name):
                    p.data =((metaGF_dict[name])).detach()
            return None

    def _unflatten_grad(self, grads, shapes):
        unflatten_grad, idx = [], 0
        for shape in shapes:
            length = np.prod(shape)
            unflatten_grad.append(grads[idx:idx + length].view(shape).clone())
            idx += length
        return unflatten_grad

    def _flatten_grad(self, grads, shapes):
        flatten_grad = torch.cat([g.flatten() for g in grads])
        return flatten_grad

    def _retrieve_grad(self, model, oldmodel, idx, weightmodel):
        '''
        get the gradient of the parameters of the network with specific
        objective

        output:
        - grad: a list of the gradient of the parameters
        - shape: a list of the shape of the parameters
        - has_grad: a list of mask represent whether the parameter has gradient
        '''
        from collections import OrderedDict
        Grad_Dict = OrderedDict()
        for n, p in oldmodel.named_parameters():
            # if p.grad is None: continue
            # tackle the multi-head scenario
            if not weightmodel.module.weightlist[idx].gradlist.__contains__(n):
                # Grad_Dict[n] = torch.zeros_like(p).to(p.device)
                continue
            Grad_Dict[n] = (model[n]-p.data).detach() #-g
        return Grad_Dict


    def calculatingconflict(self, model,weightmodel, Grad_Dictlist):
        '''global '''
        #normalizaing the weighting factor
        tmpGrad_Dictlist=deepcopy(Grad_Dictlist)
        for name, p in model.named_parameters():
            weight_sum = 0
            for idx in range(0, self.tasknum):
                if not weightmodel.module.weightlist[idx].gradlist.__contains__(name):
                    continue
                '''calculating gradient'''
                # layernorm
                # w_ = torch.exp(getattr(weightmodel.module.weightlist[idx], name.replace(".", "#")).w)
                w_ = (getattr(weightmodel.module.weightlist[idx], name.replace(".", "#")).w**2)
                # w_expand = self.expand(w_ / (torch.max(w_) + EPS), p)
                w_expand = self.expand(w_ / (torch.sum(w_) + EPS), p)
                weight_sum = weight_sum + w_expand

            for idx in range(0, self.tasknum):
                if not weightmodel.module.weightlist[idx].gradlist.__contains__(name):
                    continue
                '''calculating gradient'''
                # layernorm
                # w_ = torch.exp(getattr(weightmodel.module.weightlist[idx], name.replace(".", "#")).w)
                w_ = (getattr(weightmodel.module.weightlist[idx], name.replace(".", "#")).w ** 2)
                # w_expand = self.expand(w_ / (torch.max(w_) + EPS), p)
                w_expand = self.expand(w_ / (torch.sum(w_) + EPS), p)
                tmpGrad_Dictlist[idx][name] = w_expand * Grad_Dictlist[idx][name]/(weight_sum+EPS)  # reallocating the imortance channel for each exit

        glist = []
        for idx in range(0, self.tasknum):
            tmp_list = []
            for name, oldp in model.named_parameters():
                with torch.no_grad():
                    p = tmpGrad_Dictlist[idx][name]  #
                    adjusted_p = p  # reallocating the imortance channel for each exit
                    tmp_list.append(adjusted_p.flatten())
            glist.append(torch.cat(tmp_list))
        '''NxMxD ,N is the number of task and M means the number of the shared channel,D means the dimension of the gradients'''
        shared_matrix = torch.stack(glist)
        # normalize_direction = shared_matrix / (gradient_norm + self.eps)
        '''calculating the conflict map----cosine-similarity*scale_ratio'''
        conflictmap = shared_matrix @ shared_matrix.transpose(-2, -1)
        normfactor = conflictmap + EPS
        normfactor = 1. / torch.sqrt(torch.diag(normfactor))

        a = normfactor.unsqueeze(0)
        b = normfactor.unsqueeze(1)
        normfactor = b @ a


        '''calculating the conflict per databatch'''
        Conflict_LOSSlist = []
        for name, p in model.named_parameters():
            if p.dim() < 4:
                continue
            tmp_sumlist = []
            # check if shared
            shared = 0
            for idx in range(0, self.tasknum):
                if not tmpGrad_Dictlist[idx].__contains__(name):
                    continue
                shared += 1
            if shared < 2:
                continue

            for idx in range(0, self.tasknum):
                if not tmpGrad_Dictlist[idx].__contains__(name):
                    continue

                p = tmpGrad_Dictlist[idx][name]  #
                tmp_sumlist.append(p.view(p.shape[0] * p.shape[1], -1))

            '''NxCxD N is the number of the task, C is the number of connection, D is the feature dim'''
            shared_matrix = torch.stack(tmp_sumlist)
            shared_matrix = rearrange(shared_matrix, "N C D->C N D")
            # C*N*N
            conflictmap = shared_matrix @ shared_matrix.transpose(-2, -1)
            conflictmap = -conflictmap * (normfactor.unsqueeze(0)).expand_as(conflictmap)
            conflictloss = torch.nn.functional.relu(conflictmap).sum()
            # conflictloss = (conflictmap).sum()
            Conflict_LOSSlist.append(conflictloss)

        conflictloss1 = (torch.stack(Conflict_LOSSlist)).sum()
        return conflictloss1
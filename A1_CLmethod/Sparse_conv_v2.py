import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import torch
# from G0_Gradient_tools.Binary_step import Differentiable_step
import math
from torch.nn.modules.conv import _ConvTransposeNd
from torch.nn.common_types import _size_1_t, _size_2_t, _size_3_t
from torch.nn.modules.utils import _single, _pair, _triple, _reverse_repeat_tuple
from typing import Optional, List, Tuple
'''Using the fusion-weight to dynamically pruning the weight'''
'''The shared model parameters are just responsible for learning patterns'''
'''10.10'''
import torch.jit as jit
from copy import deepcopy
IFsparsity=False
global mode

def copybetweenSparseCompact(model_copied,model_copyto):


    namelist=[]
    for name in model_copied.state_dict():
        namelist.append(name)

    compactnamelist=[]
    for name in model_copyto.state_dict():
        compactnamelist.append(name)


    assert (len(compactnamelist)==len(namelist))
    ####transfering
    from collections import OrderedDict
    state_dict_compact=OrderedDict()
    for i in range(0,len(namelist)):
        state_dict_compact[compactnamelist[i]]=model_copied.state_dict()[namelist[i]]

    model_copyto.load_state_dict(state_dict_compact)

    # x = torch.rand(1, 3, 384, 768, dtype=torch.float32).cuda()
    # torch.backends.cudnn.deterministic = True
    # y=model_sparse(x)
    # y_=model_compact(x)
    # print(torch.sum(abs(y-y_)))

    return model_copyto


#'weighting',"differentialupdate"
def expand(w, grad):
    # outc, inc = w.size()
    w = w.unsqueeze(2).unsqueeze(3)
    w_expand = w.expand_as(grad)
    return w_expand


class SparseConv(nn.Module):
    def __init__(self,in_channels, channels, kernel_size=3, stride=1, padding=0, bias=True):
        super(SparseConv,self).__init__()
        self.in_channels=in_channels
        self.out_channels=channels
        self.kernel_size=[kernel_size,kernel_size]
        self.stride=[stride,stride]
        self.padding=[padding,padding]
        # nn.Conv2d
        self.weight= nn.Parameter(nn.init.kaiming_normal_(torch.zeros(self.out_channels, self.in_channels, self.kernel_size[0], self.kernel_size[1], requires_grad=True),mode='fan_out', nonlinearity='relu'))
        self.weight= nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        # if bias:
        #     self.bias = nn.Parameter(torch.empty(channels))
        # else:
        #     self.bias = None
        if bias:
            self.bias = nn.Parameter(torch.empty(channels))
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in)
            nn.init.uniform_(self.bias, -bound, bound)
        else:
            self.bias = None
        self.groups=1
        # self.stepfunction=Differentiable_step
    def forward(self,x,fusionweight=None):
        # global mode
        The_other_condition=False #for compatible with cooperation
        if fusionweight is not None and fusionweight.dim()==1:
            if fusionweight[0]==-99999:
                The_other_condition=True

        if fusionweight is None or The_other_condition:
            if self.bias is not None:
                y=torch.nn.functional.conv2d(x,weight=self.weight,padding=self.padding,stride=self.stride,groups=self.groups,bias=self.bias)
            else:
                y = torch.nn.functional.conv2d(x, weight=self.weight, padding=self.padding, stride=self.stride,
                                               groups=self.groups)

        elif fusionweight.dim()==2:

            w=F.normalize(self.weight.view(self.out_channels,self.in_channels,-1),dim=2)
            w=w.view(self.out_channels,self.in_channels,self.kernel_size[0],self.kernel_size[1])
            # w_ = torch.abs(fusionweight)
            w_=fusionweight
            p = w_.unsqueeze(2).unsqueeze(3)
            connection_level = p.expand_as(self.weight)
            # if self.kernel_size[0] == 1:
            #     print("here")
            #     print(fusionweight)
            #     print(fusionweight.shape)
            #     print(fusionweight.norm())
            if self.bias is not None:
                y = torch.nn.functional.conv2d(x, weight=w*connection_level, padding=self.padding, stride=self.stride,
                                           groups=self.groups,bias=self.bias)
            else:
                y = torch.nn.functional.conv2d(x, weight=w * connection_level, padding=self.padding,
                                               stride=self.stride,
                                               groups=self.groups)
        else:
            if self.bias is not None:
                y=torch.nn.functional.conv2d(x,weight=fusionweight,padding=self.padding,stride=self.stride,groups=self.groups,bias=self.bias)
            else:
                y = torch.nn.functional.conv2d(x, weight=fusionweight, padding=self.padding, stride=self.stride,
                                               groups=self.groups)
        # if fusionweight is None:
        #     y=torch.nn.functional.conv2d(x,weight=self.weights,padding=self.padding,stride=self.stride,groups=self.groups)
        # else:
        #     y = torch.nn.functional.conv2d(x, weight=self.weights*fusionweight, padding=self.padding, stride=self.stride,
        #                                    groups=self.groups)
        # print(y.norm())
        return y


class SparseTransPoseConv(_ConvTransposeNd):
    def __init__(
            self,
            in_channels: int,
            out_channels: int,
            kernel_size: _size_2_t,
            stride: _size_2_t = 1,
            padding: _size_2_t = 0,
            output_padding: _size_2_t = 0,
            groups: int = 1,
            bias: bool = True,
            dilation: int = 1,
            padding_mode: str = 'zeros'
    ):
        kernel_size = _pair(kernel_size)
        stride = _pair(stride)
        padding = _pair(padding)
        dilation = _pair(dilation)
        output_padding = _pair(output_padding)
        super(SparseTransPoseConv, self).__init__(
            in_channels, out_channels, kernel_size, stride, padding, dilation,
            True, output_padding, groups, bias, padding_mode)

    def forward(self,x,fusionweight=None,output_size: Optional[List[int]] = None):
        # global mode
        if self.padding_mode != 'zeros':
            raise ValueError('Only `zeros` padding mode is supported for ConvTranspose1d')

            # One cannot replace List by Tuple or Sequence in "_output_padding" because
            # TorchScript does not support `Sequence[T]` or `Tuple[T, ...]`.
        output_padding = self._output_padding(
            x, output_size, self.stride, self.padding, self.kernel_size, self.dilation)  # type: ignore

        '''---------------------------sy---------------------------------'''
        The_other_condition=False #for compatible with cooperation
        if fusionweight is not None and fusionweight.dim()==1:
            if fusionweight[0]==-99999:
                The_other_condition=True

        if fusionweight is None or The_other_condition:
            y=F.conv_transpose2d(
                x, self.weight, self.bias, self.stride, self.padding,
                output_padding, self.groups, self.dilation)

        elif fusionweight.dim()==2:
            w=F.normalize(self.weight.view(self.in_channels,self.out_channels,-1),dim=2)
            w=w.view(self.in_channels,self.out_channels,self.kernel_size[0],self.kernel_size[1])
            # w_ = torch.abs(fusionweight)
            w_ = fusionweight
            p = w_.unsqueeze(2).unsqueeze(3)
            connection_level = p.expand_as(self.weight)

            y = F.conv_transpose2d(
                x, w*connection_level, self.bias, self.stride, self.padding,
                output_padding, self.groups, self.dilation)
            # if self.bias is not None:
            #     y = torch.nn.functional.conv2d(x, weight=w*connection_level, padding=self.padding, stride=self.stride,
            #                                groups=self.groups,bias=self.bias)
            # else:
            #     y = torch.nn.functional.conv2d(x, weight=w * connection_level, padding=self.padding,
            #                                    stride=self.stride,
            #                                    groups=self.groups)
        else:
            y = F.conv_transpose2d(
                x, fusionweight, self.bias, self.stride, self.padding,
                output_padding, self.groups, self.dilation)
            # if self.bias is not None:
            #     y=torch.nn.functional.conv2d(x,weight=fusionweight,padding=self.padding,stride=self.stride,groups=self.groups,bias=self.bias)
            # else:
            #     y = torch.nn.functional.conv2d(x, weight=fusionweight, padding=self.padding, stride=self.stride,
            #                                    groups=self.groups)

        '''---------------------------sy---------------------------------'''
        return y

class ResBlock_v1(nn.Module):
    def __init__(self, chan):
        super().__init__()
        self.net = nn.ModuleList([
            SparseConv(chan, chan, 3, padding=1),
            nn.ReLU(),
            SparseConv(chan, chan, 3, padding=1),
            nn.ReLU(),
            SparseConv(chan, chan, 1)]
        )

    def forward(self, x, fusionweight=None, paramslist=None):
        # return self.net(x) + x
        inputx=x
        for layer in self.net:
            if isinstance(layer, SparseConv):
                if fusionweight is not None and len(paramslist) > 0:
                    name = paramslist[0]
                    p = fusionweight[name]
                    x = layer(x, p)
                    paramslist.remove(name)
                    # paramslist.remove(name.replace('.weight', '.bias'))  ##bias is shared
                else:
                    x = layer(x)
            elif isinstance(layer, SparseTransPoseConv):
                if fusionweight is not None and len(paramslist) > 0:
                    name = paramslist[0]
                    p = fusionweight[name]
                    x = layer(x, p)
                    paramslist.remove(name)
                    # paramslist.remove(name.replace('.weight', '.bias'))  ##bias is shared
                else:
                    x = layer(x)
            else:
                x = layer(x)

        return x+inputx

def infer_Modulelist(x,module,fusionweight=None, paramslist=None):
    for layer in module:
        if isinstance(layer, SparseConv):
            if fusionweight is not None and len(paramslist) > 0:
                name = paramslist[0]
                p = fusionweight[name]
                x = layer(x, p)
                paramslist.remove(name)
                # paramslist.remove(name.replace('.weight', '.bias'))  ##bias is shared
            else:
                x = layer(x)
        elif isinstance(layer, SparseTransPoseConv):
            if fusionweight is not None and len(paramslist) > 0:
                name = paramslist[0]
                p = fusionweight[name]
                x = layer(x, p)
                paramslist.remove(name)
                # paramslist.remove(name.replace('.weight', '.bias'))  ##bias is shared
            else:
                x = layer(x)
        elif isinstance(layer,ResBlock_v1):
            x = layer(x,fusionweight,paramslist)
        else:
            x = layer(x)

    return x


from torch.nn.modules.batchnorm import _NormBase
# from torch.tensor import Tensor
# nn.BatchNorm2d
class Sparse_BN(_NormBase):
    '''The dynamic will cause negative influence to the running mean ? because different routes will have different means'''
    def __init__(self,num_features, eps=1e-5, momentum=0.1, affine=True,
                 track_running_stats=True):
        super(Sparse_BN,self).__init__( num_features, eps, momentum, affine, track_running_stats)
        self.stepfunction = Differentiable_step
    def forward(self, input,weight=None,bias=None,threshold=None):

        # exponential_average_factor is set to self.momentum
        # (when it is available) only so that it gets updated
        # in ONNX graph when this node is exported to ONNX.
        if self.momentum is None:
            exponential_average_factor = 0.0
        else:
            exponential_average_factor = self.momentum

        if self.training and self.track_running_stats:
            # TODO: if statement only here to tell the jit to skip emitting this when it is None
            if self.num_batches_tracked is not None:  # type: ignore
                self.num_batches_tracked = self.num_batches_tracked + 1  # type: ignore
                if self.momentum is None:  # use cumulative moving average
                    exponential_average_factor = 1.0 / float(self.num_batches_tracked)
                else:  # use exponential moving average
                    exponential_average_factor = self.momentum

        r"""
        Decide whether the mini-batch stats should be used for normalization rather than the buffers.
        Mini-batch stats are used in training mode, and in eval mode when buffers are None.
        """
        if self.training:
            bn_training = True
        else:
            bn_training = (self.running_mean is None) and (self.running_var is None)

        r"""
        Buffers are only updated if they are to be tracked and we are in training mode. Thus they only need to be
        passed when the update should occur (i.e. in training mode when they are tracked), or when buffer stats are
        used for normalization (i.e. in eval mode when buffers are not None).
        """
        assert self.running_mean is None or isinstance(self.running_mean, torch.Tensor)
        assert self.running_var is None or isinstance(self.running_var, torch.Tensor)

        if weight is not None and bias is not None:

            # tmpweight=torch.abs(weight.squeeze())+0*self.weight
            # tmpbias=bias.squeeze()+0*self.bias
            if weight.dim()==2:
                tmpweight = torch.abs(weight.squeeze()) * torch.sign(self.weight)
                tmpbias = torch.abs(bias.squeeze()) * torch.sign(self.bias)
                # tmpweight=torch.abs(weight.squeeze())+0*self.weight
                # tmpbias=bias.squeeze()+0*self.bias
            else:
                tmpweight = (weight)
                tmpbias = bias

            # print(tmpweight.shape)
            # print("here")
            # raise("...")
            return F.batch_norm(
                input,
                # If buffers are not to be tracked, ensure that they won't be updated
                self.running_mean if not self.training or self.track_running_stats else None,
                self.running_var if not self.training or self.track_running_stats else None,
                tmpweight, tmpbias, bn_training, exponential_average_factor, self.eps)
        else:
            return F.batch_norm(
                input,
                # If buffers are not to be tracked, ensure that they won't be updated
                self.running_mean if not self.training or self.track_running_stats else None,
                self.running_var if not self.training or self.track_running_stats else None,
                self.weight, self.bias, bn_training, exponential_average_factor, self.eps)


def meta_fusingModel(model, weightmodel, tasknum,taskid):
    '''updating the forward params'''
    from collections import OrderedDict
    meta_connection_weight = OrderedDict()

    coun_4D=-1
    for name, p_ in model.named_parameters():
        weight_sum = 0
        if p_.dim() == 4:
            coun_4D+=1
            if coun_4D>len(weightmodel.conv_deconvlist)-1:
                conv_deconvid=-1
            else:
                conv_deconvid=weightmodel.conv_deconvlist[coun_4D]
            weightslist = []

            if name in weightmodel.no_sharedparalist:
                meta_connection_weight[name] = None
                continue

            for idx in range(0, tasknum):
                tmpweight = getattr(weightmodel.weightlist[idx], name.replace(".", "#")).w
                if tmpweight is None:
                    continue
                '''calculating gradient'''
                tmpconnection = torch.abs(tmpweight)
                if conv_deconvid==0:
                    p = tmpconnection / (1e-4 * torch.sum(tmpconnection, dim=1, keepdim=True) + 1).pow(0.75)
                elif conv_deconvid==1:
                    # print("deconv_para:"+name)
                    # print(p_.shape)
                    p = tmpconnection / (1e-4 * torch.sum(tmpconnection, dim=0, keepdim=True) + 1).pow(0.75)
                else:
                    continue
                if idx == taskid:
                    weights=2
                else:
                    weights=1
                weight_sum += weights
                weightslist.append(weights * p)

            if len(weightslist):
                meta_connection_weight[name] = torch.sum(torch.stack(weightslist), dim=0) / (weight_sum + 1e-20)
            else:
                meta_connection_weight[name] = None

    return meta_connection_weight


def meta_fusingModel_v2(model, weightmodellist, tasknum,taskid,random_drop=False):
    '''updating the forward params'''
    from collections import OrderedDict
    meta_connection_weight = OrderedDict()

    coun_4D=-1
    if taskid>0:
        auxratio=(1/10)/(taskid) #indicates the task ratio of other auxiliary task is 1/10
    else:
        auxratio=0

    targetratio=1-auxratio*(taskid)
    for name, p_ in model.named_parameters():
        weight_sum = 0
        if p_.dim() == 4:
            coun_4D+=1
            if coun_4D>len(weightmodellist[0].conv_deconvlist)-1:
                conv_deconvid=-1
            else:
                conv_deconvid=weightmodellist[0].conv_deconvlist[coun_4D]
            weightslist = []

            if name in weightmodellist[0].no_sharedparalist:
                meta_connection_weight[name] = None
                continue

            for idx in range(0, taskid+1):
                tmpweight = getattr(weightmodellist[idx].weightlist[0], name.replace(".", "#")).w
                if tmpweight is None:
                    continue
                '''calculating gradient'''
                tmpconnection = torch.abs(tmpweight)

                '''random-selecting topk parameters'''
                if random_drop:
                    if tmpconnection.shape[1]>32 and idx==taskid:
                        _,ind=torch.topk(-tmpconnection,int(tmpconnection.shape[1]*0.8),dim=1,largest=True)
                        torch.scatter(tmpconnection,dim=1,index=ind,value=0)
                        # print("sparse.....")
                        # exit()

                if conv_deconvid==0:
                    p = tmpconnection / (1e-4 * torch.sum(tmpconnection, dim=1, keepdim=True) + 1).pow(0.75)
                    # p = tmpconnection / (1e-1 * torch.sum(tmpconnection, dim=1, keepdim=True))
                elif conv_deconvid==1:
                    # print("deconv_para:"+name)
                    # print(p_.shape)
                    p = tmpconnection / (1e-4 * torch.sum(tmpconnection, dim=0, keepdim=True) + 1).pow(0.75)
                else:
                    continue
                if idx == taskid:
                    weights=targetratio
                else:
                    weights=auxratio
                weight_sum += weights

                weightslist.append(weights * p)

            if len(weightslist):
                meta_connection_weight[name] = torch.sum(torch.stack(weightslist), dim=0) / (weight_sum + 1e-20)
                # assert weight_sum==1
            else:
                meta_connection_weight[name] = None


    return meta_connection_weight




def meta_fusingModel_v3_Markov(model, weightmodellist,taskid,random_drop=False):
    '''updating the forward params'''
    from collections import OrderedDict
    meta_connection_weight = OrderedDict()

    coun_4D=-1
    if taskid>0:
        auxratio=(1/10)/(taskid) #indicates the task ratio of other auxiliary task is 1/10
    else:
        auxratio=0

    targetratio=1-auxratio*(taskid)
    for name, p_ in model.named_parameters():
        weight_sum = 0
        if p_.dim() == 4:
            coun_4D+=1
            if coun_4D>len(weightmodellist[0].conv_deconvlist)-1:
                conv_deconvid=-1
            else:
                conv_deconvid=weightmodellist[0].conv_deconvlist[coun_4D]
            weightslist = []

            if name in weightmodellist[0].no_sharedparalist:
                meta_connection_weight[name] = None
                continue

            for idx in range(0, taskid+1):
                tmpweight = getattr(weightmodellist[idx].weightlist[0], name.replace(".", "#")).w
                if tmpweight is None:
                    continue
                '''calculating gradient'''
                tmpconnection = torch.abs(tmpweight)
                if conv_deconvid==0:
                    p = tmpconnection / (1e-4 * torch.sum(tmpconnection, dim=1, keepdim=True) + 1).pow(0.75)
                    # p = tmpconnection / (1e-1 * torch.sum(tmpconnection, dim=1, keepdim=True))
                elif conv_deconvid==1:
                    # print("deconv_para:"+name)
                    # print(p_.shape)
                    p = tmpconnection / (1e-4 * torch.sum(tmpconnection, dim=0, keepdim=True) + 1).pow(0.75)
                else:
                    continue
                if idx == taskid:
                    weights=targetratio
                else:
                    weights=auxratio
                weight_sum += weights

                weightslist.append(weights * p)

            if len(weightslist):
                meta_connection_weight[name] = torch.sum(torch.stack(weightslist), dim=0) / (weight_sum + 1e-20)
                # assert weight_sum==1
            else:
                meta_connection_weight[name] = None


    return meta_connection_weight




def meta_fusingModel_selectingoneroutes_randompermutation(model, weightmodellist, tasknum,taskid,Grad_dict,alpha=None):
    '''updating the forward params'''
    from collections import OrderedDict
    meta_connection_weight = OrderedDict()

    coun_4D = -1
    if alpha is None:
        alpha = torch.from_numpy(np.random.uniform(0., 0.5, 1)).cuda().float()
    for name, p_ in model.named_parameters():
        if p_.dim() == 4:
            coun_4D += 1
            weightslist = []
            if name in weightmodellist[taskid].no_sharedparalist:
                meta_connection_weight[name] = None
                continue

            idx = taskid
            tmpweight = getattr(weightmodellist[idx].weightlist[0], name.replace(".", "#")).w
            if tmpweight is None:
                continue
            '''calculating gradient'''
            tmpconnection = torch.abs(tmpweight)
            p = tmpconnection / (1e-4 * torch.sum(tmpconnection, dim=1, keepdim=True) + 1).pow(0.75)
            weightslist.append(p)


            with torch.no_grad():
                previouweightlist=[]
                if taskid>0:
                    with torch.no_grad():
                        for idx in range(taskid-1, taskid):
                            tmpweight = getattr(weightmodellist[idx].weightlist[0], name.replace(".", "#")).w
                            if tmpweight is None:
                                continue
                            '''calculating gradient'''
                            tmpconnection = torch.abs(tmpweight)
                            p = tmpconnection / (1e-4 * torch.sum(tmpconnection, dim=1, keepdim=True) + 1).pow(0.75)
                            previouweightlist.append(p)


            if len(weightslist):
                if len(previouweightlist):
                    tmp=weightslist[0]
                    a= tmp + alpha *(torch.mean(torch.stack(previouweightlist), dim=0)-tmp)
                    meta_connection_weight[name]=a
                else:
                    tmp = weightslist[0]

                    # if Grad_dict.__contains__(name.replace(".", "#") + '.w'):
                    #     estimated_gradient = Grad_dict[name.replace(".", "#") + '.w']
                    #     _, ind = torch.topk(-estimated_gradient, int(tmpconnection.shape[1] * 0.4), dim=0,
                    #                         largest=True)
                    #     random_weird = torch.ones_like(ind).cuda().float() * 0.01
                    #     a = torch.scatter_add(tmp, dim=0, index=ind, src=random_weird)
                    #
                    # else:
                    #     a=tmp
                    meta_connection_weight[name] =tmp
            else:
                meta_connection_weight[name] = None

    return meta_connection_weight


def meta_fusingModel_selectingoneroutes(model, weightmodellist,taskid,random_drop=False):
    '''updating the forward params'''
    from collections import OrderedDict
    meta_connection_weight = OrderedDict()

    coun_4D=-1
    for name, p_ in model.named_parameters():
        weight_sum = 0
        if p_.dim() == 4:
            coun_4D+=1
            if coun_4D>len(weightmodellist[taskid].conv_deconvlist)-1:
                conv_deconvid=-1
            else:
                conv_deconvid=weightmodellist[taskid].conv_deconvlist[coun_4D]
            weightslist = []

            if name in weightmodellist[taskid].no_sharedparalist:
                meta_connection_weight[name] = None
                continue


            idx=taskid
            tmpweight = getattr(weightmodellist[idx].weightlist[0], name.replace(".", "#")).w
            if tmpweight is None:
                continue
            '''calculating gradient'''
            tmpconnection = torch.abs(tmpweight)

            '''random-selecting topk parameters'''
            if random_drop:
                if tmpconnection.shape[1]>32 and idx==taskid:
                    _,ind=torch.topk(-tmpconnection,int(tmpconnection.shape[1]*0.8),dim=1,largest=True)
                    torch.scatter(tmpconnection,dim=1,index=ind,value=0)
                    # print("sparse.....")
                    # exit()

            if conv_deconvid==0:
                p = tmpconnection / (1e-4 * torch.sum(tmpconnection, dim=1, keepdim=True) + 1).pow(0.75)
                # p = tmpconnection / (1e-1 * torch.sum(tmpconnection, dim=1, keepdim=True))
            elif conv_deconvid==1:
                # print("deconv_para:"+name)
                # print(p_.shape)
                p = tmpconnection / (1e-4 * torch.sum(tmpconnection, dim=0, keepdim=True) + 1).pow(0.75)
            else:
                continue

            weightslist.append(p)

            if len(weightslist):
                meta_connection_weight[name] = p
                # assert weight_sum==1
            else:
                meta_connection_weight[name] = None


    # for name, p_ in model.named_parameters():
    #     weight_sum = 0
    #     if p_.dim() == 4:
    #         coun_4D+=1
    #         if coun_4D>len(weightmodellist[0].conv_deconvlist)-1:
    #             conv_deconvid=-1
    #         else:
    #             conv_deconvid=weightmodellist[0].conv_deconvlist[coun_4D]
    #         weightslist = []
    #
    #         if name in weightmodellist[0].no_sharedparalist:
    #             meta_connection_weight[name] = None
    #             continue
    #
    #         idx=taskid
    #         tmpweight = getattr(weightmodellist[idx].weightlist[0], name.replace(".", "#")).w
    #         if tmpweight is None:
    #             meta_connection_weight[name] = None
    #             continue
    #         '''calculating gradient'''
    #         tmpconnection = torch.abs(tmpweight)
    #         if conv_deconvid==0:
    #             p = tmpconnection / (1e-4 * torch.sum(tmpconnection, dim=1, keepdim=True) + 1).pow(0.75)
    #         elif conv_deconvid==1:
    #             # print("deconv_para:"+name)
    #             # print(p_.shape)
    #             p = tmpconnection / (1e-4 * torch.sum(tmpconnection, dim=0, keepdim=True) + 1).pow(0.75)
    #         else:
    #             meta_connection_weight[name] = None
    #             continue
    #
    #         meta_connection_weight[name] = p

    return meta_connection_weight



def meta_fusingModel_selectingoneroutes_nonormalize(model, weightmodellist, tasknum,taskid,random_drop=False):
    '''updating the forward params'''
    from collections import OrderedDict
    meta_connection_weight = OrderedDict()

    coun_4D=-1
    for name, p_ in model.named_parameters():
        weight_sum = 0
        if p_.dim() == 4:
            coun_4D+=1
            if coun_4D>len(weightmodellist[taskid].conv_deconvlist)-1:
                conv_deconvid=-1
            else:
                conv_deconvid=weightmodellist[taskid].conv_deconvlist[coun_4D]
            weightslist = []

            if name in weightmodellist[taskid].no_sharedparalist:
                meta_connection_weight[name] = None
                continue


            idx=taskid
            tmpweight = getattr(weightmodellist[idx].weightlist[0], name.replace(".", "#")).w
            if tmpweight is None:
                continue
            '''calculating gradient'''
            tmpconnection = torch.abs(tmpweight)



            if conv_deconvid==0:
                p = tmpconnection
                # p = tmpconnection / (1e-1 * torch.sum(tmpconnection, dim=1, keepdim=True))
            elif conv_deconvid==1:
                # print("deconv_para:"+name)
                # print(p_.shape)
                p = tmpconnection
            else:
                continue

            weightslist.append(p)

            if len(weightslist):
                meta_connection_weight[name] = p
                # assert weight_sum==1
            else:
                meta_connection_weight[name] = None

    return meta_connection_weight


def meta_fusingModel_avg(model, weightmodellist, tasknum,taskid,random_drop=False):
    '''updating the forward params'''
    from collections import OrderedDict
    meta_connection_weight = OrderedDict()

    coun_4D=-1
    for name, p_ in model.named_parameters():
        weight_sum = 0
        if p_.dim() == 4:
            coun_4D+=1
            if coun_4D>len(weightmodellist[0].conv_deconvlist)-1:
                conv_deconvid=-1
            else:
                conv_deconvid=weightmodellist[0].conv_deconvlist[coun_4D]
            weightslist = []

            if name in weightmodellist[0].no_sharedparalist:
                meta_connection_weight[name] = None
                continue

            for idx in range(0, taskid+1):
                tmpweight = getattr(weightmodellist[idx].weightlist[0], name.replace(".", "#")).w
                if tmpweight is None:
                    continue
                '''calculating gradient'''
                tmpconnection = torch.abs(tmpweight)

                if conv_deconvid==0:
                    p = tmpconnection / (1e-4 * torch.sum(tmpconnection, dim=1, keepdim=True) + 1).pow(0.75)
                    # p = tmpconnection / (1e-1 * torch.sum(tmpconnection, dim=1, keepdim=True))
                elif conv_deconvid==1:
                    # print("deconv_para:"+name)
                    # print(p_.shape)
                    p = tmpconnection / (1e-4 * torch.sum(tmpconnection, dim=0, keepdim=True) + 1).pow(0.75)
                else:
                    continue
                if idx == taskid:
                    weights=1
                else:
                    weights=1
                weight_sum += weights

                weightslist.append(weights * p)

            if len(weightslist):
                meta_connection_weight[name] = torch.sum(torch.stack(weightslist), dim=0) / (weight_sum + 1e-20)
                # assert weight_sum==1
            else:
                meta_connection_weight[name] = None
    return meta_connection_weight







def meta_fusingModel_v3_randompermutation_markov(model, weightmodellist,taskid):
    '''updating the forward params'''
    from collections import OrderedDict
    meta_connection_weight = OrderedDict()

    coun_4D=-1
    if taskid>0:
        auxratio=(1/10)/(taskid) #indicates the task ratio of other auxiliary task is 1/10
    else:
        auxratio=0
    targetratio=1-auxratio*(taskid)

    alpha = torch.from_numpy(np.random.uniform(0, 0.5, 1)).cuda().float()
    for name, p_ in model.named_parameters():
        weight_sum = 0
        if p_.dim() == 4:
            coun_4D+=1
            if coun_4D>len(weightmodellist[0].conv_deconvlist)-1:
                conv_deconvid=-1
            else:
                conv_deconvid=weightmodellist[0].conv_deconvlist[coun_4D]
            weightslist = []

            if name in weightmodellist[0].no_sharedparalist:
                meta_connection_weight[name] = None
                continue

            for idx in range(0, taskid+1):
                tmpweight = getattr(weightmodellist[idx].weightlist[0], name.replace(".", "#")).w
                if tmpweight is None:
                    continue
                '''calculating gradient'''
                tmpconnection = torch.abs(tmpweight)
                if conv_deconvid==0:
                    p = tmpconnection / (1e-4 * torch.sum(tmpconnection, dim=1, keepdim=True) + 1).pow(0.75)
                elif conv_deconvid==1:
                    # print("deconv_para:"+name)
                    # print(p_.shape)
                    p = tmpconnection / (1e-4 * torch.sum(tmpconnection, dim=0, keepdim=True) + 1).pow(0.75)
                else:
                    continue
                if idx == taskid:
                    weights=targetratio
                else:
                    weights=auxratio
                weight_sum += weights

                weightslist.append(weights * p)

            previouweightlist=[]
            if taskid>0:
                with torch.no_grad():
                    for idx in range(0, taskid):
                        tmpweight = getattr(weightmodellist[idx].weightlist[0], name.replace(".", "#")).w
                        if tmpweight is None:
                            continue
                        '''calculating gradient'''
                        tmpconnection = torch.abs(tmpweight)
                        if conv_deconvid == 0:
                            p = tmpconnection / (1e-4 * torch.sum(tmpconnection, dim=1, keepdim=True) + 1).pow(0.75)
                        elif conv_deconvid == 1:
                            # print("deconv_para:"+name)
                            # print(p_.shape)
                            p = tmpconnection / (1e-4 * torch.sum(tmpconnection, dim=0, keepdim=True) + 1).pow(0.75)
                        else:
                            continue


                        previouweightlist.append(p.detach())


            if len(weightslist):
                if len(previouweightlist):
                    tmp=torch.sum(torch.stack(weightslist), dim=0) / (
                                weight_sum + 1e-20)
                    meta_connection_weight[name] = tmp + alpha *(torch.mean(torch.stack(previouweightlist), dim=0)-tmp)
                else:
                    tmp = torch.sum(torch.stack(weightslist), dim=0) / (
                            weight_sum + 1e-20)
                    # with torch.no_grad():
                    #     randomdir = torch.randn(tmp.size()).cuda()
                    #     randomdir_ = randomdir / (torch.norm(randomdir, dim=-1, keepdim=True) + 1e-20)
                    #     randomdir_ = torch.norm(tmp, dim=-1, keepdim=True) * randomdir_

                    meta_connection_weight[name] = tmp

                assert weight_sum==1
            else:
                meta_connection_weight[name] = None

    return meta_connection_weight




def meta_fusingModel_v2_randompermutation(model, weightmodellist, tasknum,taskid):
    '''updating the forward params'''
    from collections import OrderedDict
    meta_connection_weight = OrderedDict()

    coun_4D=-1
    if taskid>0:
        auxratio=(1/10)/(taskid) #indicates the task ratio of other auxiliary task is 1/10
    else:
        auxratio=0
    targetratio=1-auxratio*(taskid)

    alpha = torch.from_numpy(np.random.uniform(0, 0.5, 1)).cuda().float()
    for name, p_ in model.named_parameters():
        weight_sum = 0
        if p_.dim() == 4:
            coun_4D+=1
            if coun_4D>len(weightmodellist[0].conv_deconvlist)-1:
                conv_deconvid=-1
            else:
                conv_deconvid=weightmodellist[0].conv_deconvlist[coun_4D]
            weightslist = []

            if name in weightmodellist[0].no_sharedparalist:
                meta_connection_weight[name] = None
                continue

            for idx in range(0, taskid+1):
                tmpweight = getattr(weightmodellist[idx].weightlist[0], name.replace(".", "#")).w
                if tmpweight is None:
                    continue
                '''calculating gradient'''
                tmpconnection = torch.abs(tmpweight)
                if conv_deconvid==0:
                    p = tmpconnection / (1e-4 * torch.sum(tmpconnection, dim=1, keepdim=True) + 1).pow(0.75)
                elif conv_deconvid==1:
                    # print("deconv_para:"+name)
                    # print(p_.shape)
                    p = tmpconnection / (1e-4 * torch.sum(tmpconnection, dim=0, keepdim=True) + 1).pow(0.75)
                else:
                    continue
                if idx == taskid:
                    weights=targetratio
                else:
                    weights=auxratio
                weight_sum += weights

                weightslist.append(weights * p)

            previouweightlist=[]
            if taskid>0:
                with torch.no_grad():
                    for idx in range(0, taskid):
                        tmpweight = getattr(weightmodellist[idx].weightlist[0], name.replace(".", "#")).w
                        if tmpweight is None:
                            continue
                        '''calculating gradient'''
                        tmpconnection = torch.abs(tmpweight)
                        if conv_deconvid == 0:
                            p = tmpconnection / (1e-4 * torch.sum(tmpconnection, dim=1, keepdim=True) + 1).pow(0.75)
                        elif conv_deconvid == 1:
                            # print("deconv_para:"+name)
                            # print(p_.shape)
                            p = tmpconnection / (1e-4 * torch.sum(tmpconnection, dim=0, keepdim=True) + 1).pow(0.75)
                        else:
                            continue


                        previouweightlist.append(p.detach())


            if len(weightslist):
                if len(previouweightlist):
                    tmp=torch.sum(torch.stack(weightslist), dim=0) / (
                                weight_sum + 1e-20)
                    meta_connection_weight[name] = tmp + alpha *(torch.mean(torch.stack(previouweightlist), dim=0)-tmp)
                else:
                    tmp = torch.sum(torch.stack(weightslist), dim=0) / (
                            weight_sum + 1e-20)
                    # with torch.no_grad():
                    #     randomdir = torch.randn(tmp.size()).cuda()
                    #     randomdir_ = randomdir / (torch.norm(randomdir, dim=-1, keepdim=True) + 1e-20)
                    #     randomdir_ = torch.norm(tmp, dim=-1, keepdim=True) * randomdir_

                    meta_connection_weight[name] = tmp

                assert weight_sum==1
            else:
                meta_connection_weight[name] = None

    return meta_connection_weight



def meta_fusingModel_twomodel(model, oldroute,newroutemodel,taskid,random_drop=False):
    '''updating the forward params'''
    from collections import OrderedDict
    meta_connection_weight = OrderedDict()

    coun_4D=-1


    for name, p_ in model.named_parameters():

        if p_.dim() == 4:
            coun_4D+=1
            if coun_4D>len(newroutemodel.conv_deconvlist)-1:
                conv_deconvid=-1
            else:
                conv_deconvid=newroutemodel.conv_deconvlist[coun_4D]
            weightslist = []

            beta = 1.0 / (taskid + 1)
            beta = 0.5
            with torch.no_grad():

                # tmpweight = abs(getattr(oldroute.weightlist[0], name.replace(".", "#")).w)
                # if tmpweight is not None:
                #     p = tmpweight / (1e-4 * torch.sum(tmpweight, dim=1, keepdim=True) + 1).pow(0.75)
                #     weightslist.append(0.1 * p)
                assert oldroute.__contains__(name)
                if oldroute.__contains__(name):
                    tmpconnection=oldroute[name]

                    # if tmpconnection.shape[1]>10000:
                    #     _,ind=torch.topk(-tmpconnection,int(tmpconnection.shape[1]*0.9),dim=1,largest=True)
                    #     tmp=torch.scatter(tmpconnection,dim=1,index=ind,value=0)
                    #     weightslist.append(tmp)
                    # else:
                    p = tmpconnection
                    beta_v = torch.ones_like(p)*(1-beta)
                    if tmpconnection.shape[1]>64:
                        _,ind=torch.topk(tmpconnection,int(tmpconnection.shape[1]*0.5),dim=1,largest=True)
                        tmpbeta_v=torch.scatter(beta_v,dim=1,index=ind,value=1)
                    else:
                        tmpbeta_v =beta_v



                    weightslist.append(p)
                    # weightslist.append(p)



            if name in newroutemodel.no_sharedparalist:
                meta_connection_weight[name] = None
                continue

            tmpweight = getattr(newroutemodel.weightlist[0], name.replace(".", "#")).w
            if tmpweight is None:
                continue
            '''calculating gradient'''
            tmpconnection = torch.abs(tmpweight)

            '''random-selecting topk parameters'''
            if random_drop:
                if tmpconnection.shape[1]>32:
                    _,ind=torch.topk(-tmpconnection,int(tmpconnection.shape[1]*0.8),dim=1,largest=True)
                    torch.scatter(tmpconnection,dim=1,index=ind,value=0)
                    # print("sparse.....")
                    # exit()

            if conv_deconvid==0:
                p = tmpconnection / (1e-4 * torch.sum(tmpconnection, dim=1, keepdim=True) + 1).pow(0.75)
                # p = tmpconnection / (1e-1 * torch.sum(tmpconnection, dim=1, keepdim=True))
            elif conv_deconvid==1:
                # print("deconv_para:"+name)
                # print(p_.shape)
                p = tmpconnection / (1e-4 * torch.sum(tmpconnection, dim=0, keepdim=True) + 1).pow(0.75)
            else:
                continue

            # weightslist.append((1-tmpbeta_v)*p)
            weightslist.append(p)
            if len(weightslist):
                meta_connection_weight[name] = torch.sum(torch.stack(weightslist), dim=0)
                # assert weight_sum==1
            else:
                meta_connection_weight[name] = None

    return meta_connection_weight



def meta_fusingModel_twomodel_randompermutation(model, oldroute,newroutemodel,taskid,random_drop=False):
    '''updating the forward params'''
    from collections import OrderedDict
    meta_connection_weight = OrderedDict()

    coun_4D=-1


    alpha = torch.from_numpy(np.random.uniform(0, 0.5, 1)).cuda().float()
    for name, p_ in model.named_parameters():
        weight_sum = 0
        if p_.dim() == 4:
            coun_4D+=1
            if coun_4D>len(newroutemodel.conv_deconvlist)-1:
                conv_deconvid=-1
            else:
                conv_deconvid=newroutemodel.conv_deconvlist[coun_4D]
            weightslist = []
            if oldroute.__contains__(name):
                weightslist.append(oldroute[name])

            if name in newroutemodel.no_sharedparalist:
                meta_connection_weight[name] = None
                continue
            if not newroutemodel.weightlist[0].gradlist.__contains__(name):
                continue

            tmpweight = getattr(newroutemodel.weightlist[0], name.replace(".", "#")).w
            if tmpweight is None:
                continue
            '''calculating gradient'''
            tmpconnection = torch.abs(tmpweight)

            '''random-selecting topk parameters'''
            if random_drop:
                if tmpconnection.shape[1] > 32:
                    _, ind = torch.topk(-tmpconnection, int(tmpconnection.shape[1] * 0.8), dim=1, largest=True)
                    torch.scatter(tmpconnection, dim=1, index=ind, value=0)
                    # print("sparse.....")
                    # exit()

            if conv_deconvid == 0:
                p = tmpconnection / (1e-4 * torch.sum(tmpconnection, dim=1, keepdim=True) + 1).pow(0.75)
                # p = tmpconnection / (1e-1 * torch.sum(tmpconnection, dim=1, keepdim=True))
            elif conv_deconvid == 1:
                # print("deconv_para:"+name)
                # print(p_.shape)
                p = tmpconnection / (1e-4 * torch.sum(tmpconnection, dim=0, keepdim=True) + 1).pow(0.75)
            else:
                continue

            weightslist.append(p)


            if len(weightslist):
                if len(weightslist)==2:
                    tmp = torch.mean(torch.stack(weightslist), dim=0)
                    meta_connection_weight[name] = tmp + alpha * (weightslist[0] - tmp)
                else:
                    meta_connection_weight[name] = torch.mean(torch.stack(weightslist), dim=0)
            else:
                meta_connection_weight[name] = None
    return meta_connection_weight





def weighting_themodel(model, weightmodel):
    ##soft weighting the routes
    # dynamically soft-pruning the network
    model_dict = deepcopy(model.state_dict())
    for name in model_dict:
        if weightmodel.__contains__(name):
            w = weightmodel[name]
            if model_dict[name].dim() == 4:
                if w is not None:
                    # print(name)
                    gate = w
                    outc, inc, k, k = model_dict[name].size()
                    f= F.normalize(model_dict[name].view(outc, inc, -1), dim=2)
                    f = f.view(outc, inc, k, k)

                    p = gate.unsqueeze(2).unsqueeze(3)
                    connection_level = p.expand_as(f)
                    # if k == 1:
                    #     print("here")
                    #     print(w.shape)
                    #     print(w)
                    #     print(w.norm())

                    nanmask = torch.isnan(f * connection_level)
                    if nanmask.sum():
                        raise ("nan detected")
                    model_dict[name]=(f*connection_level)
                else:
                    pass
            # elif model_dict[name].dim() == 1:
            #     if w is not None:
            #         if name.__contains__('weight'):
            #             tmpconnection = torch.abs(w).squeeze()
            #         else:
            #             tmpconnection = torch.abs(w).squeeze()
            #         nanmask = torch.isnan(tmpconnection)
            #         if nanmask.sum():
            #             raise ("nan detected")
            #         model_dict[name] = tmpconnection* torch.sign( model_dict[name] )
            #     else:
            #         pass

    model.load_state_dict(model_dict)


# def deepcopy_parameter(model, oldmodel,weightmodel):
#     with torch.no_grad():
#         for n, p in model.named_parameters():
#             if p.dim()==4 and n not in weightmodel.no_sharedparalist:
#                 p.data=deepcopy(oldmodel.state_dict()[n])

def deepcopy_parameter(model, oldmodel,weightmodel):
    with torch.no_grad():
        for n, p in model.named_parameters():
            if p.dim()==4 and n not in weightmodel.no_sharedparalist:
                p.data=deepcopy(oldmodel.state_dict()[n])
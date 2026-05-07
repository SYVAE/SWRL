import torch
import torch.nn.functional as F
import torch.nn as nn
from typing import Optional, Any
from torch import Tensor
class BN_featurehook(nn.Module):
    '''
    Implementation of the forward hook to track feature statistics and compute a loss on them.
    Will compute mean and variance, and will use l2 as a loss
    '''
    def __init__(self, module,num_features,running_mean,running_var,device,dtype):
        super(BN_featurehook,self).__init__()
        factory_kwargs = {'device': device, 'dtype': dtype}
        self.hook = module.register_forward_hook(self.hook_fn)
        self.r_feature=0
        self.mean=torch.zeros(num_features, **factory_kwargs)
        self.var=torch.ones(num_features, **factory_kwargs)
        self.num_batches_tracked=torch.tensor(0, dtype=torch.long,
                                          **{k: v for k, v in factory_kwargs.items() if k != 'dtype'})
        self.momentum=0.1
        self.affine=False
        self.eps=1e-5
        self.training=True
        self.track_running_stats=True
        self.target_mean=running_mean
        self.target_var=running_var
        # self.register_buffer('running_mean', torch.zeros(num_features, **factory_kwargs))
        # self.register_buffer('running_var', torch.ones(num_features, **factory_kwargs))
        # self.running_mean: Optional[Tensor]
        # self.running_var: Optional[Tensor]
        # self.register_buffer('num_batches_tracked',
        #                      torch.tensor(0, dtype=torch.long,
        #                                   **{k: v for k, v in factory_kwargs.items() if k != 'dtype'}))

        self.weight=None
        self.bias=None
    def hook_fn(self, module, input, output):
        # hook co compute deepinversion's feature distribution regularization
        nch = output.shape[1]
        mean = output.mean([0, 2, 3])
        var = output.permute(1, 0, 2, 3).contiguous().view([nch, -1]).var(1, unbiased=False)



        # TODO: if statement only here to tell the jit to skip emitting this when it is None
        if self.num_batches_tracked is not None:  # type: ignore[has-type]
            self.num_batches_tracked = self.num_batches_tracked + 1  # type: ignore[has-type]
            if self.momentum is None:  # use cumulative moving average
                exponential_average_factor = 1.0 / float(self.num_batches_tracked)
            else:  # use exponential moving average
                exponential_average_factor = self.momentum

        r"""
                Decide whether the mini-batch stats should be used for normalization rather than the buffers.
                Mini-batch stats are used in training mode, and in eval mode when buffers are None.
                """

        bn_training = True

        r"""
        Buffers are only updated if they are to be tracked and we are in training mode. Thus they only need to be
        passed when the update should occur (i.e. in training mode when they are tracked), or when buffer stats are
        used for normalization (i.e. in eval mode when buffers are not None).
        """
        F.batch_norm(
            output,
            # If buffers are not to be tracked, ensure that they won't be updated
            self.mean,
            self.var,
            self.weight,
            self.bias,
            bn_training,
            exponential_average_factor,
            self.eps,
        )

    def report_dif(self):

        var_difference=torch.sum(abs(self.var-self.target_var))
        mean_difference=torch.sum(abs(self.mean-self.target_mean))
        # print(var_difference)
        return var_difference,mean_difference
    def close(self):
        self.hook.remove()




class BN_featurehook_Repair(nn.Module):
    '''
    Implementation of the forward hook to track feature statistics and compute a loss on them.
    Will compute mean and variance, and will use l2 as a loss
    '''
    def __init__(self, module,fusionmean,fusionvar,mean,var,device,dtype):
        super(BN_featurehook_Repair,self).__init__()
        factory_kwargs = {'device': device, 'dtype': dtype}
        self.hook = module.register_forward_hook(self.hook_fn)
        self.mean=fusionmean
        self.var=fusionvar


        self.affine=True
        self.eps=1e-5
        self.training=True
        self.track_running_stats=True

        self.weight=torch.sqrt(var[:])
        self.bias=mean[:]
    def hook_fn(self, module, input, output):
        # hook co compute deepinversion's feature distribution regularization
        nch = input[0].shape[1]
        mean = input[0].mean([0, 2, 3])
        var = input[0].permute(1, 0, 2, 3).contiguous().view([nch, -1]).var(1, unbiased=False)

        bn_training = False

        normalize=F.batch_norm(
            output,
            # If buffers are not to be tracked, ensure that they won't be updated
            self.mean,
            self.var,
            self.weight,
            self.bias,
            bn_training,
            0,
            self.eps,
        )

        # print(normalize.shape,input[0].shape,output.shape)
        # print("normdif",output.norm(),normalize.norm())
        return normalize

    def close(self):
        self.hook.remove()




class Conv_featurehook(nn.Module):
    '''
    Implementation of the forward hook to track feature statistics and compute a loss on them.
    Will compute mean and variance, and will use l2 as a loss
    '''
    def __init__(self, module,num_features,running_mean,running_var,device,dtype):
        super(Conv_featurehook,self).__init__()
        factory_kwargs = {'device': device, 'dtype': dtype}
        self.hook = module.register_forward_hook(self.hook_fn)
        self.r_feature=0
        self.mean=torch.zeros(num_features, **factory_kwargs)
        self.var=torch.ones(num_features, **factory_kwargs)
        self.num_batches_tracked=torch.tensor(0, dtype=torch.long,
                                          **{k: v for k, v in factory_kwargs.items() if k != 'dtype'})
        self.momentum=0.1
        self.affine=False
        self.eps=1e-5
        self.training=True
        self.track_running_stats=True
        self.target_mean=running_mean
        self.target_var=running_var

        self.featurelist=[]

        self.weight=None
        self.bias=None
    def hook_fn(self, module, input, output):
        # hook co compute deepinversion's feature distribution regularization
        nch = input[0].shape[1]
        mean = input[0].mean([0, 2, 3])
        var = input[0].permute(1, 0, 2, 3).contiguous().view([nch, -1]).var(1, unbiased=False)

        self.featurelist.append(mean)


        # # TODO: if statement only here to tell the jit to skip emitting this when it is None
        # if self.num_batches_tracked is not None:  # type: ignore[has-type]
        #     self.num_batches_tracked = self.num_batches_tracked + 1  # type: ignore[has-type]
        #     if self.momentum is None:  # use cumulative moving average
        #         exponential_average_factor = 1.0 / float(self.num_batches_tracked)
        #     else:  # use exponential moving average
        #         exponential_average_factor = self.momentum
        #
        # r"""
        #         Decide whether the mini-batch stats should be used for normalization rather than the buffers.
        #         Mini-batch stats are used in training mode, and in eval mode when buffers are None.
        #         """
        #
        # bn_training = True
        #
        # r"""
        # Buffers are only updated if they are to be tracked and we are in training mode. Thus they only need to be
        # passed when the update should occur (i.e. in training mode when they are tracked), or when buffer stats are
        # used for normalization (i.e. in eval mode when buffers are not None).
        # """
        # F.batch_norm(
        #     output,
        #     # If buffers are not to be tracked, ensure that they won't be updated
        #     self.mean,
        #     self.var,
        #     self.weight,
        #     self.bias,
        #     bn_training,
        #     exponential_average_factor,
        #     self.eps,
        # )

    def report_dif(self):

        var_difference=torch.sum(abs(self.var-self.target_var))
        mean_difference=torch.sum(abs(self.mean-self.target_mean))
        # print(var_difference)
        return var_difference,mean_difference
    def close(self):
        self.hook.remove()

import math
from collections import defaultdict
import torch
from torch.optim.optimizer import Optimizer
from copy import deepcopy
class Adam_NSPDR(Optimizer):
    r"""Implements Adam algorithm.

    It has been proposed in `Adam: A Method for Stochastic Optimization`_.

    Arguments:
        params (iterable): iterable of parameters to optimize or dicts defining
            parameter groups
        lr (float, optional): learning rate (default: 1e-3)
        betas (Tuple[float, float], optional): coefficients used for computing
            running averages of gradient and its square (default: (0.9, 0.999))
        eps (float, optional): term added to the denominator to improve
            numerical stability (default: 1e-8)
        weight_decay (float, optional): weight decay (L2 penalty) (default: 0)
        amsgrad (boolean, optional): whether to use the AMSGrad variant of this
            algorithm from the paper `On the Convergence of Adam and Beyond`_
            (default: False)

    .. _Adam\: A Method for Stochastic Optimization:
        https://arxiv.org/abs/1412.6980
    .. _On the Convergence of Adam and Beyond:
        https://openreview.net/forum?id=ryQu7f-RZ
    """

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, svd=False, thres=1.001,
                 weight_decay=0, BEHINDLAYER=10,amsgrad=False):
        if not 0.0 <= lr:
            raise ValueError("Invalid learning rate: {}".format(lr))
        if not 0.0 <= eps:
            raise ValueError("Invalid epsilon value: {}".format(eps))
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(
                "Invalid beta parameter at index 0: {}".format(betas[0]))
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(
                "Invalid beta parameter at index 1: {}".format(betas[1]))
        defaults = dict(lr=lr, betas=betas, eps=eps,
                        weight_decay=weight_decay, amsgrad=amsgrad, svd=svd,
                        thres=thres)
        super(Adam_NSPDR, self).__init__(params, defaults)

        self.eigens = defaultdict(dict)
        self.eigens_previous = defaultdict(dict)

        self.transforms = defaultdict(dict)
        self.transformsR = defaultdict(dict)
        self.switch = True
        self.pure_NSP = defaultdict(dict)
        self.BEHINDLAYER = BEHINDLAYER
        # print(self.BEHINDLAYER)
        # exit(0)

    def __setstate__(self, state):
        super(Adam_NSPDR, self).__setstate__(state)
        for group in self.param_groups:
            group.setdefault('amsgrad', False)
            group.setdefault('svd', False)

    def step(self, closure=None):
        """Performs a single optimization step.

        Arguments:
            closure (callable, optional): A closure that reevaluates the model
                and returns the loss.
        """
        loss = None
        if closure is not None:
            loss = closure()

        for group in self.param_groups:
            svd = group['svd']
            for p in group['params']:
                if p.grad is None:
                    continue
                grad = p.grad.data
                if grad.is_sparse:
                    raise RuntimeError(
                        'Adam does not support sparse gradients, please consider SparseAdam instead')

                update = self.get_update(group, grad, p)
                # print(svd,len(self.transforms),self.switch)
                if svd and len(self.transforms) > 0 and self.switch:
                    # print("Null space")
                    if len(update.shape) == 4:
                        # the transpose of the manuscript
                        if self.transformsR.__contains__(p):
                            update_1 = torch.mm(update.view(update.size(
                                0), -1), self.transforms[p]).view_as(update)

                            update_2 = torch.mm(self.transformsR[p], update.view(update.size(
                                0), -1)).view_as(update)

                            if update_2.norm() > update_1.norm():
                                update_ = update_2
                                # print("selecting others")
                            else:
                                update_ = update_1
                        else:
                            update_ = torch.mm(update.view(update.size(
                                0), -1), self.transforms[p]).view_as(update)
                    else:
                        if self.transformsR.__contains__(p):
                            update_1 = torch.mm(update, self.transforms[p])
                            update_2 = torch.mm(update, self.transformsR[p])
                            if update_2.norm() > update_1.norm():
                                update_ = update_2
                            else:
                                update_ = update_1
                        elif self.transforms.__contains__(p):
                            update_ = torch.mm(update, self.transforms[p])
                        else:
                            update_ = update

                else:
                    # print("no Null space")
                    update_ = update
                p.data.add_(update_)
        return loss

    def get_transforms(self):
        for group in self.param_groups:
            svd = group['svd']
            if svd is False:
                continue

            depthcount = 0
            for p in group['params']:
                if not self.eigens.__contains__(p):
                    continue
                if not self.eigens[p].__contains__('eigen_value'):
                    continue
                if self.pure_NSP.__contains__(p):
                    thres = 1  # lower threshold
                else:
                    thres = group['thres']
                depthcount += 1
                if depthcount < self.BEHINDLAYER:
                    # print("----min eigen value:{}".format(self.eigens[p]['eigen_value'][-1]))

                    ind = self.eigens[p]['eigen_value'] <= self.eigens[p]['eigen_value'][-1] * thres
                    basis = self.eigens[p]['eigen_vector'][:, ind]
                    # basis = self.eigens[p]['eigen_vector'][:, 0:2]
                    # basis = self.eigens[p]['eigen_vector']
                    transform = torch.mm(basis, basis.transpose(1, 0))
                    self.transforms[p] = transform / torch.norm(transform)
                    self.transforms[p].detach_()
                    self.eigens[p]["basis"] = basis
                else:
                    # print("----min eigen value:{}".format(self.eigens[p]['eigen_value'][-1]))
                    # ind = self.eigens[p]['eigen_value'] <= self.eigens[p]['eigen_value'][-1] * 1
                    ind = self.eigens[p]['eigen_value'] <= self.eigens[p]['realminvalue'] * thres
                    basis = self.eigens[p]['eigen_vector'][:, ind]
                    # basis = self.eigens[p]['eigen_vector'][:, 0:2]
                    # basis = self.eigens[p]['eigen_vector']
                    transform = torch.mm(basis, basis.transpose(1, 0))
                    self.transforms[p] = transform / torch.norm(transform)
                    self.transforms[p].detach_()
                    self.eigens[p]["basis"] = basis

        # print("get transformer",len(self.transforms))
    def get_previouseigens_reloading(self, step_checkpoint):
        for group in self.param_groups:
            depthcount = 0
            matchednum = 0
            for p in group['params']:
                # print("ADAMDRNSP:{}".format(p.shape))
                depthcount += 1
                for p_old in step_checkpoint:
                    if p_old.dim() == p.dim():

                        tmpmatchedim = 0
                        for dimidx in range(0, p_old.dim()):
                            if p_old.shape[dimidx] == p.shape[dimidx]:
                                tmpmatchedim += 1

                        if tmpmatchedim == p_old.dim():
                            dif = torch.sum(abs(p_old.to(p.device) - p))
                            if dif == 0:
                                matchednum += 1
                                eigen = self.eigens_previous[p]
                                # eigen["eigen_value"]=None
                                # eigen['eigen_vector'] =None
                                if not step_checkpoint[p_old].__contains__("basis"):
                                    # print("here")
                                    pass
                                else:
                                    # print("matched")
                                    eigen["basis"] = ((step_checkpoint[p_old])["basis"])
                                    self.eigens[p]["basis"]= ((step_checkpoint[p_old])["basis"])
            print("matched:{}/{}".format(matchednum, len(step_checkpoint)))
            if matchednum>0:
                assert matchednum==len(step_checkpoint)
            print("matched:{}/{}".format(matchednum, len(step_checkpoint)))

    def get_transforms_concatprevious(self):
        for group in self.param_groups:
            svd = group['svd']
            if svd is False:
                continue

            depthcount = 0
            for p in group['params']:
                if not self.eigens.__contains__(p):
                    continue
                if not self.eigens[p].__contains__('eigen_value'):
                    continue
                if self.pure_NSP.__contains__(p):
                    thres = 1  # lower threshold
                else:
                    thres = group['thres']
                depthcount += 1
                if depthcount < self.BEHINDLAYER:
                    # print("----min eigen value:{}".format(self.eigens[p]['eigen_value'][-1]))

                    ind = self.eigens[p]['eigen_value'] <= self.eigens[p]['eigen_value'][-1] * thres
                    basis = self.eigens[p]['eigen_vector'][:, ind]

                    '''previous basis'''
                    basis_old = self.eigens_previous[p]['basis']

                    '''concatent basis'''
                    k = basis.shape[1]
                    cat_basis = torch.cat([basis_old, basis], dim=1)
                    tmp = cat_basis.transpose(1, 0) @ cat_basis
                    _, Lambda, V = torch.svd(tmp, some=False)
                    maincomponents = V[:, :k]
                    basis = cat_basis @ maincomponents
                    # basis=cat_basis

                    transform = torch.mm(basis, basis.transpose(1, 0))
                    self.transforms[p] = transform / torch.norm(transform)
                    self.transforms[p].detach_()
                    self.eigens[p]["basis"] = basis
                else:
                    # ind = self.eigens[p]['eigen_value'] <= self.eigens[p]['eigen_value'][-1] * 1
                    ind = self.eigens[p]['eigen_value'] <= self.eigens[p]['realminvalue'] * thres
                    basis = self.eigens[p]['eigen_vector'][:, ind]

                    '''previous basis'''
                    basis_old = self.eigens_previous[p]['basis']

                    '''concatent basis'''
                    k = basis.shape[1]
                    cat_basis = torch.cat([basis_old, basis], dim=1)
                    tmp = cat_basis.transpose(1, 0) @ cat_basis
                    _, Lambda, V = torch.svd(tmp, some=False)
                    maincomponents = V[:, :k]
                    basis = cat_basis @ maincomponents
                    # basis = cat_basis

                    transform = torch.mm(basis, basis.transpose(1, 0))
                    self.transforms[p] = transform / torch.norm(transform)
                    self.transforms[p].detach_()
                    self.eigens[p]["basis"] = basis


                    # ind = self.eigens[p]['eigen_valueR'] <= self.eigens[p]['eigen_valueR'][-1]* thres
                    # basis = self.eigens[p]['eigen_vectorR'][:, ind]
                    # transform = torch.mm(basis, basis.transpose(1, 0))
                    # self.transformsR[p] = transform / torch.norm(transform)
                    # self.transformsR[p].detach_()

    def get_eigens(self, fea_in, fea_in_backward):
        for group in self.param_groups:
            svd = group['svd']
            if svd is False:
                continue

            depthcount = 0
            for p in group['params']:
                if not fea_in.__contains__(p):
                    continue
                # if p.grad is None:
                #     continue

                # print(p.shape)
                depthcount += 1
                # if self.pure_NSP.__contains__(p):
                #    print("parameters using NSP")
                # print(depthcount,self.BEHINDLAYER)
                if depthcount <self.BEHINDLAYER:
                    eigen = self.eigens[p]
                    _, eigen_value, eigen_vector = torch.svd(fea_in[p], some=False)
                    # print(depthcount,eigen_value.shape[0],eigen_vectorL.shape[0])
                    eigen['eigen_value'] = eigen_value
                    eigen['eigen_vector'] = eigen_vector
                    eigen['realminvalue'] = eigen_value[-1]
                else:
                    eigen = self.eigens[p]
                    eigen_vectorL, eigen_value, eigen_vectorR = torch.svd(fea_in_backward[p], some=False)
                    eigen_valueR = deepcopy(eigen_value)
                    # print(depthcount, eigen_value.shape[0], eigen_vectorL.shape[0])
                    maxdim = eigen_vectorL.shape[0]
                    # if eigen_vectorR.shape[0]>maxdim:
                    #     maxdim=eigen_vectorR.shape[0]
                    eigen['realminvalue'] = eigen_value[-1]
                    if eigen_value.shape[0] < eigen_vectorL.shape[0]:
                        eigen_value = torch.cat(
                            [eigen_value, torch.zeros(maxdim - eigen_value.shape[0]).to(eigen_value.device)], dim=0)
                        # eigen_vectorL=eigen_vectorL[:,:eigen_value.shape[0]]

                    if eigen_valueR.shape[0] < eigen_vectorR.shape[0]:
                        # eigen_valueR=torch.cat([eigen_valueR,torch.zeros(eigen_vectorR.shape[0]-eigen_valueR.shape[0]).to(eigen_valueR.device)],dim=0)
                        eigen_vectorR = eigen_vectorR[:, :eigen_value.shape[0]]

                    eigen['eigen_value'] = eigen_value
                    eigen['eigen_valueR'] = eigen_valueR
                    eigen['eigen_vector'] = eigen_vectorL
                    eigen['eigen_vectorR'] = eigen_vectorR

        # for k in self.eigens:
        #     print(self.eigens[k]['eigen_vector'].shape)
        # exit(0)
        # print(depthcount)

    def get_eigens_adavanced(self, fea_in, fea_in_backward,fea_in_old, fea_in_backward_old,old_egiens):
        for group in self.param_groups:
            svd = group['svd']
            if svd is False:
                continue

            depthcount = 0
            for p in group['params']:
                if not fea_in.__contains__(p):
                    continue
                # if p.grad is None:
                #     continue
                # print(p.shape)
                depthcount += 1
                # if self.pure_NSP.__contains__(p):
                #    print("parameters using NSP")
                if depthcount <self.BEHINDLAYER:
                    eigen = self.eigens[p]
                    _, eigen_value, eigen_vector = torch.svd(fea_in[p]+fea_in_old[p], some=False)
                    # print(depthcount,eigen_value.shape[0],eigen_vectorL.shape[0])
                    eigen['eigen_value'] = eigen_value
                    eigen['eigen_vector'] = eigen_vector
                    eigen['realminvalue'] = eigen_value[-1]

                else:
                    eigen = self.eigens[p]
                    eigen_vectorL, eigen_value, eigen_vectorR = torch.svd(fea_in_backward[p]+fea_in_backward_old[p], some=False)
                    eigen_valueR = deepcopy(eigen_value)
                    # print("here",depthcount, eigen_value.shape[0], eigen_vectorL.shape[0])
                    maxdim = eigen_vectorL.shape[0]
                    # if eigen_vectorR.shape[0]>maxdim:
                    #     maxdim=eigen_vectorR.shape[0]
                    eigen['realminvalue'] = eigen_value[-1]
                    if eigen_value.shape[0] < eigen_vectorL.shape[0]:
                        eigen_value = torch.cat(
                            [eigen_value, torch.zeros(maxdim - eigen_value.shape[0]).to(eigen_value.device)], dim=0)
                        # eigen_vectorL=eigen_vectorL[:,:eigen_value.shape[0]]

                    if eigen_valueR.shape[0] < eigen_vectorR.shape[0]:
                        # eigen_valueR=torch.cat([eigen_valueR,torch.zeros(eigen_vectorR.shape[0]-eigen_valueR.shape[0]).to(eigen_valueR.device)],dim=0)
                        eigen_vectorR = eigen_vectorR[:, :eigen_value.shape[0]]

                    eigen['eigen_value'] = eigen_value
                    eigen['eigen_valueR'] = eigen_valueR
                    eigen['eigen_vector'] = eigen_vectorL
                    eigen['eigen_vectorR'] = eigen_vectorR
        # exit(0)
        # print(depthcount)

    def get_update(self, group, grad, p):
        amsgrad = group['amsgrad']
        state = self.state[p]

        # State initialization
        if len(state) == 0:
            state['step'] = 0
            # Exponential moving average of gradient values
            state['exp_avg'] = torch.zeros_like(p.data)
            # Exponential moving average of squared gradient values
            state['exp_avg_sq'] = torch.zeros_like(p.data)
            if amsgrad:
                # Maintains max of all exp. moving avg. of sq. grad. values
                state['max_exp_avg_sq'] = torch.zeros_like(p.data)

        exp_avg, exp_avg_sq = state['exp_avg'], state['exp_avg_sq']
        if amsgrad:
            max_exp_avg_sq = state['max_exp_avg_sq']
        beta1, beta2 = group['betas']

        state['step'] += 1

        if group['weight_decay'] != 0:
            grad.add_(group['weight_decay'], p.data)

        # Decay the first and second moment running average coefficient
        exp_avg.mul_(beta1).add_(1 - beta1, grad)
        exp_avg_sq.mul_(beta2).addcmul_(1 - beta2, grad, grad)
        if amsgrad:
            # Maintains the maximum of all 2nd moment running avg. till now
            torch.max(max_exp_avg_sq, exp_avg_sq, out=max_exp_avg_sq)
            # Use the max. for normalizing running avg. of gradient
            denom = max_exp_avg_sq.sqrt().add_(group['eps'])
        else:
            denom = exp_avg_sq.sqrt().add_(group['eps'])

        bias_correction1 = 1 - beta1 ** state['step']
        bias_correction2 = 1 - beta2 ** state['step']
        step_size = group['lr'] * \
                    math.sqrt(bias_correction2) / bias_correction1
        update = - step_size * exp_avg / denom
        return update


    def get_eigens_reloading(self,step_checkpoint):
        for group in self.param_groups:
            depthcount = 0
            matchednum=0
            for p in group['params']:
                if p.grad is None:
                    continue

                # print(p.shape)
                depthcount += 1
                for p_old in step_checkpoint["eigens"]:
                    if p_old.dim()==p.dim():
                        tmpmatchedim=0
                        for dimidx in range(0,p_old.dim()):
                            if p_old.shape[dimidx]==p.shape[dimidx]:
                                tmpmatchedim+=1
                        if tmpmatchedim==p_old.dim():
                            dif=torch.sum(abs(p_old.to(p.device)-p))
                            if dif==0:
                                matchednum+=1
                                eigen=self.eigens[p]
                                # eigen["eigen_value"]=None
                                # eigen['eigen_vector'] =None
                                if not step_checkpoint["eigens"][p_old].__contains__("eigen_value"):
                                    print("here")
                                else:
                                    eigen["eigen_value"]=((step_checkpoint["eigens"][p_old])["eigen_value"])
                                    eigen["eigen_vector"]=((step_checkpoint["eigens"][p_old])["eigen_vector"])

            print("matched:{}/{}".format(matchednum,len(step_checkpoint["eigens"])))

        ##get transforms
        for group in self.param_groups:
            depthcount = 0
            matchednum=0
            for p in group['params']:
                if p.grad is None:
                    continue

                # print(p.shape)
                depthcount += 1
                for p_old in step_checkpoint["transforms"]:
                    if p_old.dim()==p.dim():

                        tmpmatchedim=0
                        for dimidx in range(0,p_old.dim()):
                            if p_old.shape[dimidx]==p.shape[dimidx]:
                                tmpmatchedim+=1

                        if tmpmatchedim==p_old.dim():
                            dif=torch.sum(abs(p_old.to(p.device)-p))
                            if dif==0:
                                matchednum+=1
                                self.transforms[p]=(step_checkpoint["transforms"][p_old]).to(p.device)


            print("matched:{}/{}".format(matchednum,len(step_checkpoint["transforms"])))


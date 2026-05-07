import time
import torch
import torch.nn as nn
from types import MethodType
# from tensorboardX import SummaryWriter
from datetime import datetime

from A1_CLmethod.DifUpdate import update_module
from A1_CLmethod.utils.metric import accumulate_acc, AverageMeter, Timer
from A1_CLmethod.utils.utils import count_parameter, factory
from A1_CLmethod import CLlearner_IMGMMF
from collections import defaultdict
# from A1_CLmethod.DeepDream_higherOrder_randomstimulus import *
from A1_CLmethod.DeepDream_higherOrderV2 import *
import re

class Feature_recording():
    def __init__(self,model,task):
        super(Feature_recording, self).__init__()
        self.fea_in=defaultdict(dict)
        self.model=model
        self.task=task
        self.hooklist=[]
        self.register_hook()
    def register_hook(self):
        modules = []
        for n, m in self.model.named_modules():
            if isinstance(m, nn.Conv2d):
                modules.append(m)
            # elif isinstance(m,nn.Linear) and n=="last.{}".format(self.task+1):
            #     modules.append(m)

        for m in modules:
           self.hooklist.append( m.register_forward_hook(self.compute_mean))
    def delete_hook(self):
        for hook in self.hooklist:
            hook.remove()
    def compute_mean(self,module, fea_in, fea_out):
        if fea_out[0].dim()==3:
            batchmean=torch.relu(fea_out)
            b,c,h,w=batchmean.shape
            # print(fea_out.shape)
            meanoutputfeature=torch.mean(batchmean.view(b,c,-1),dim=2)
            self.fea_in[module.weight]=meanoutputfeature
        else:
            batchmean = torch.relu(fea_out)
            self.fea_in[module.weight] = batchmean
        torch.cuda.empty_cache()
        return None

class CLlearner():
    def __init__(self, agent_config, args, tasknum):
        '''
        :param agent_config (dict): lr=float,momentum=float,weight_decay=float,
                                    schedule=[int],  # The last number in the list is the end of epoch
                                    model_type=str,model_name=str,out_dim={task:dim},model_weights=str
                                    force_single_head=bool
                                    print_freq=int
                                    gpuid=[int]
        '''

        self.log = print if agent_config['print_freq'] > 0 else lambda \
                *args: None  # Use a void function to replace the print
        self.config = agent_config
        self.args=args
        self.log(agent_config)
        # If out_dim is a dict, there is a list of tasks. The model will have a head for each task.
        self.num_task = tasknum
        self.multihead = True if len(self.config['out_dim']) >1 else False  # A convenience flag to indicate multi-head/task
        # self.num_task = len(self.config['out_dim']) if len(
        #     self.config['out_dim']) > 1 else None

        '''------------------Model Definition&Loss function Definition(replaced by users)-------------------'''
        self.model = self.create_model()
        # self.pre_model = self.create_model()
        # self.pre_model2 = self.create_model()
        self.model = self.model.cuda()
        self.criterion_fn = nn.CrossEntropyLoss()
        self.criterion_fn = self.criterion_fn.cuda()
        self.empFI = False
        self.svd_lr = self.config['model_lr']  # first task
        self.task_count = 0
        self.init_model_optimizer()
        '''------------------Model Definition&Loss function Definition(replaced by users)-------------------'''

        # Default: 'ALL' means all output nodes are active # Set a interger here for the incremental class scenario
        self.valid_out_dim = 'ALL'

        self.clf_param_num = count_parameter(self.model)
        self.reg_step = 0
        # self.summarywritter = SummaryWriter(
        #     './log/' + datetime.now().strftime('%Y-%m-%d_%H-%M-%S'))
        self.log('#param of model:{}'.format(self.clf_param_num))
        self.reset_model_optimizer = agent_config['reset_model_opt']

        '''---------------Meta-weighted Fusion Variable Definition---------------'''
        from collections import OrderedDict
        self.Grad_Dict = OrderedDict()  # recording the usage of the routes
        self.Feature_Dict=OrderedDict()
        self.weightmodellist = []
        self.Optimizerlist = []
        self.state_dictlist = []
        self.task_specificinfer = True
        self.memory_stacklist = []
        self.modelist = []
        self.modelist = []
        self.modelist.append(self.create_model())
        self.modelist.append(self.create_model())
        self.modelist[0].cuda()
        self.modelist[1].cuda()
        self.fusionroutes = None
        self.fusingmodel = None
        self.pretask = None

        '''---------------Memory Retrieval variable Definition---------------'''
        self.dreambatchsize = self.config['dreambatchsize']
        self.dreamdataloader = None
        self.current_taskid = 0
        self.tasknames = []
        parameters = dict()

        parameters["resolution"] = 224

        # parameters["resolution"] = 64
        parameters["random_label"] = False
        parameters["start_noise"] = True
        parameters["detach_student"] = False
        parameters["do_flip"] = True
        parameters["do_flip"] = False
        parameters["random_label"] = False
        parameters["store_best_images"] = True

        coefficients = dict()
        coefficients["r_feature"] = agent_config['r_feature']
        coefficients["first_bn_multiplier"] = agent_config['first_bn_multiplier']
        coefficients["tv_l1"] = agent_config['tv_l1']
        coefficients["tv_l2"] = agent_config['tv_l2']
        coefficients["l2"] = agent_config['l2']
        coefficients["lr"] = agent_config['lr']
        coefficients["main_loss_multiplier"] = agent_config['main_loss_multiplier']

        self.dreammodel = deepcopy(self.model)
        self.dream_generator = DeepInversionClass(net_teacher=self.dreammodel.cuda(),
                                                  parameters=parameters,
                                                  setting_id=1,
                                                  bs=agent_config['dreamsize'],
                                                  use_fp16=False,
                                                  criterion=nn.CrossEntropyLoss(),
                                                  coefficients=coefficients, dataloader=None,args=args)

        self.dataset_source = agent_config['dataset_source']
        self.flattenloss=5
        self.open_flatten=True
        if self.dataset_source=="rot-mnist":
            self.flattenloss=5
        else:
            self.flattenloss=0.1
        '''--------------------NSP-DR related variables'''
        self.fea_in_hook = {}
        self.fea_in = defaultdict(dict)
        self.fea_in_backward = defaultdict(dict)
        self.recording_fea_cache = OrderedDict()

        self.old_eigens = defaultdict(dict)
        self.fea_in_old = defaultdict(dict)
        self.fea_in_backward_old = defaultdict(dict)

        self.drop_num = 0

        self.regularization_terms = {}
        # self.regularization_terms_temp={}
        self.regularization_terms_temp = {'importance': OrderedDict(
        ), 'task_param': OrderedDict()}

        # self.reg_params = {n: p for n,p in self.model.named_parameters() if 'bn' in n}
        self.reg_params = {n: p for n, p in self.model.named_parameters()}
        self.params_json = {p: n for n, p in self.model.named_parameters()}



        '''12.17'''
        self.validationacc=[]
        self.dream_dataloader=None
        self.kld_loss = nn.KLDivLoss().cuda()
        self.ce_loss = nn.CrossEntropyLoss().cuda()
        self.log_softmax = nn.LogSoftmax(dim=1).cuda()
        self.softmax = nn.Softmax(dim=1).cuda()
        self.aux_dreamlossratio=0.1


        '''dream_loader'''
        self.dream_loader = None
        self.kld_loss = nn.KLDivLoss().cuda()
        self.log_softmax = nn.LogSoftmax(dim=1).cuda()
        self.softmax = nn.Softmax(dim=1).cuda()
    def create_model(self):
        cfg = self.config
        # Define the backbone (MLP, LeNet, VGG, ResNet ... etc) of model
        model = factory('models', cfg['model_type'], cfg['model_name'])(indim=(3, 224, 224),
                                                                        hiddim=None,
                                                                        outdim=100,
                                                                        args=self.args)
        # Apply network surgery to the backbone
        # Create the heads for tasks (It can be single task or multi-task)
        n_feat = model.last.in_features  # input_dim
        print(n_feat)
        # The output of the model will be a dict: {task_name1:output1, task_name2:output2 ...}
        # For a single-headed model the output will be {'All':output}
        model.last = nn.ModuleDict()
        for task, out_dim in cfg['out_dim'].items():
            model.last[task] = nn.Linear(n_feat, out_dim, bias=True)

        # Redefine the task-dependent function
        def new_logits(self, x):
            outputs = {}
            for task, func in self.last.items():
                outputs[task] = func(x)
            return outputs

        # Replace the task-dependent function
        model.logits = MethodType(new_logits, model)
        # Load pre-trained weights
        if cfg['model_weights'] is not None:
            print('=> Load model weights:', cfg['model_weights'])
            model_state = torch.load(cfg['model_weights'], map_location=lambda storage, loc: storage)  # Load to CPU.
            model.load_state_dict(model_state)
            print('=> Load Done')
        return model

    def add_valid_output_dim(self, dim=0):
        # This function is kind of ad-hoc, but it is the simplest way to support incremental class learning
        self.log('Incremental class: Old valid output dimension:',
                 self.valid_out_dim)
        if self.valid_out_dim == 'ALL':
            self.valid_out_dim = 0  # Initialize it with zero
        self.valid_out_dim += dim
        self.log('Incremental class: New Valid output dimension:',
                 self.valid_out_dim)
        return self.valid_out_dim

    def init_model_optimizer(self, ):
        '''can be replaced'''
        fea_params = [p for n, p in self.model.named_parameters(
        ) if not bool(re.match('last', n)) and 'bn' not in n]
        cls_params_all = list(p for n, p in self.model.named_children() if bool(re.match('last', n)))[0]
        print("taskcount:{}".format(self.task_count))
        cls_params = list(cls_params_all[str(self.task_count + 1)].parameters())
        bn_params = [p for n, p in self.model.named_parameters() if 'bn' in n]
        model_optimizer_arg = {'params': [{'params': fea_params, 'svd': True, 'lr': self.svd_lr,
                                           'thres': self.config['svd_thres']},
                                          {'params': cls_params, 'weight_decay': 0.0,
                                           'lr': self.config['head_lr']},
                                          {'params': bn_params, 'lr': self.config['bn_lr']}],
                               'lr': self.config['model_lr'],
                               'weight_decay': self.config['model_weight_decay'],
                               'BEHINDLAYER': self.config['BEHINDLAYER']}
        self.model_optimizer = getattr(CLlearner_IMGMMF, self.config['model_optimizer'])(**model_optimizer_arg)
        self.model_scheduler = torch.optim.lr_scheduler.MultiStepLR(self.model_optimizer,
                                                                    milestones=self.config['schedule'],
                                                                    gamma=self.config['gamma'])

    def get_params(self):
        fast_weights = []
        for p in self.model.parameters():
            fast_weights.append(p)

        return fast_weights

    def get_params_old(self):
        fast_weights = []
        for p in self.pre_model.parameters():
            fast_weights.append(p.detach())

        return fast_weights

    def update_weight(self, loss):
        """
            Add weight perturbation on the important subspace spanned by GPM for sharpness or look-ahead
            """
        tmpmodel = deepcopy(self.model)
        fast_weights = self.get_params()
        dir_weights = self.get_params_old()
        # NOTE if we want higher order grads to be allowed, change create_graph=False to True
        grads = list(torch.autograd.grad(loss, fast_weights, create_graph=True, retain_graph=True,
                                         allow_unused=True))
        # for p in self.model.parameters():
        #     print(p.grad)
        #
        # print("----")
        # for p in grads:
        #     print(p)
        #
        # exit(0)
        # for i in range(len(grads)):
        #     if grads[i] is not None:
        #         grads[i] = torch.clamp(grads[i], min=-2.0, max=2.0)

        idx = 0
        for p in tmpmodel.parameters():
            p.update = None
            if grads[idx] is not None:
                # p.update = (-grads[idx] + dir_weights[idx]) * 0.0005
                p.update = -0.5 * p.data + 0.5 * (-grads[idx]) * 0.005 + 0.5 * dir_weights[idx]
            idx += 1

        update_module(tmpmodel)


        return tmpmodel,grads

    def train_epoch_flattening(self, train_loader, epoch, count_cls_step):
        '''can be replaced'''
        '''for the first task'''
        batch_time = AverageMeter()
        data_time = AverageMeter()
        losses = AverageMeter()
        acc = AverageMeter()

        end = time.time()

        if self.dream_loader is not None:
            print("dream finetuning")
            for i, (input, target, taskid) in enumerate(self.dream_loader):
                target = target.cuda()
                input_var = torch.autograd.Variable(input).cuda()
                target_var = torch.autograd.Variable(target)

                output = self.model.forward(input_var)

                tmploss = 0
                for name in self.tasknames:
                    # if (float(name)-1)<1:
                    #     continue
                    inds = taskid == (float(name) - 1)
                    taskoutput = output[name][inds]
                    tasktarget = target_var[inds]
                    if inds.sum() > 0:
                        # '''dream'''
                        print(taskoutput.shape, tasktarget.shape)
                        tmploss += self.kld_loss(self.log_softmax(taskoutput),
                                              self.softmax(tasktarget.detach())) * inds.sum()
                        # loss += torch.nn.functional.huber_loss(taskoutput, tasktarget.detach()) * inds.sum()
                    else:
                        tmploss += 0 * taskoutput.sum()

                # tmploss = self.kld_loss(self.log_softmax(output), self.softmax(target_var.detach()))

                if len(self.regularization_terms) > 0:
                    reg_loss = self.reg_loss()
                    print("regloss", reg_loss)
                    tmploss += self.config['reg_coef'] * reg_loss

                self.model_optimizer.zero_grad()
                tmploss.backward(retain_graph=False)
                self.model_optimizer.step()
                self.model_optimizer.zero_grad()
                self.model.zero_grad()
                torch.cuda.empty_cache()

        count_idx=0
        for inputs, target, task in tqdm(train_loader):
            # print("*"*100)
            # print(inputs.mean())
            count_cls_step += 1
            data_time.update(time.time() - end)  # measure data loading time
            count_idx+=1

            if self.config['gpu']:
                inputs = inputs.cuda()
                target = target.cuda()
            output = self.model.forward(inputs)
            acc = accumulate_acc(output, target, task, acc)
            loss = self.criterion(output, target, task)

            #2025.01.21
            # if self.task_count > 0 and self.model_optimizer.switch == False:
            #     fa = self.model.features_last(inputs)
            #     fb = self.pre_model2.features_last(inputs)
            #     loss += (fa - fb).pow(2).mean()

            # tmpmodel,grads = self.update_weight(loss)
            # output = tmpmodel.forward(inputs)
            # # loss2 = self.criterion(output, target, task)
            # self.model_optimizer.zero_grad(set_to_none=True)
            # if self.dataset_source
            total_loss = loss
            # total_loss = loss
            total_loss.backward()
            self.model_optimizer.step()
            self.model_optimizer.zero_grad()
            self.model.zero_grad()


            torch.cuda.empty_cache()
            batch_time.update(time.time() - end)
            end = time.time()
            losses.update(loss, inputs.size(0))

            if self.args.debug:
                print('\033[31m' + 'debug' + '\033[0m')
                break

        self.log(' * Train Acc {acc.avg:.3f}'.format(acc=acc))
        return losses.avg, acc.avg

    def train_task(self, train_loader, val_loader=None, fastlearningShrinkFactor=1):
        self.train_model(train_loader, val_loader, fastlearningShrinkFactor)

    def train_model(self, train_loader, val_loader=None, fastlearningShrinkFactor=1):
        '''can be replaced'''
        '''Adjusting the training epochs of the rapid learning stage by fastlearningShrinkFactor'''
        count_cls_step = 0
        self.validationacc.clear()
        for epoch in range(int(self.config['schedule'][-1] * fastlearningShrinkFactor)):

            # Config the model and optimizer
            self.log('Epoch:{0}'.format(epoch))
            self.model.train()
            # self.hypermodel.eval()

            for param_group in self.model_optimizer.param_groups:
                self.log('LR:', param_group['lr'])

            self.log('Itr\t\tTime\t\t  Data\t\t  Loss\t\tAcc')
            # end = time.time()
            if self.task_count > 0 and self.model_optimizer.switch == False and self.open_flatten:
                losses, acc = self.train_epoch_flattening(train_loader, epoch, count_cls_step)
            else:
                losses, acc = self.train_epoch(train_loader, epoch, count_cls_step)
            # print('one epoch time: {}'.format(time.time() - end))
            # Evaluate the performance of current task
            if val_loader is not None:
                acc=self.validation(val_loader)
                self.validationacc.append(acc)

    def train_model_SGD(self, train_loader, val_loader=None, fastlearningShrinkFactor=1):
        '''can be replaced'''
        '''Adjusting the training epochs of the rapid learning stage by fastlearningShrinkFactor'''
        count_cls_step = 0
        self.validationacc.clear()
        for epoch in range(int(self.config['schedule'][-1] * fastlearningShrinkFactor)):

            # Config the model and optimizer
            self.log('Epoch:{0}'.format(epoch))
            self.model.train()
            # self.hypermodel.eval()

            for param_group in self.model_optimizer.param_groups:
                self.log('LR:', param_group['lr'])

            self.log('Itr\t\tTime\t\t  Data\t\t  Loss\t\tAcc')
            # end = time.time()

            losses, acc = self.train_epoch(train_loader, epoch, count_cls_step)
            # print('one epoch time: {}'.format(time.time() - end))
            # Evaluate the performance of current task
            if val_loader is not None:
                acc=self.validation(val_loader)
                self.validationacc.append(acc)

    def train_epoch(self, train_loader, epoch, count_cls_step):
        '''can be replaced'''
        batch_time = AverageMeter()
        data_time = AverageMeter()
        losses = AverageMeter()
        acc = AverageMeter()

        end = time.time()
        count_idx=0
        for inputs, target, task in tqdm(train_loader):
            # print("*"*100)
            # print(inputs.mean())
            count_cls_step += 1
            count_idx+=1
            data_time.update(time.time() - end)  # measure data loading time

            if self.config['gpu']:
                inputs = inputs.cuda()
                target = target.cuda()
            output = self.model.forward(inputs)
            loss = self.criterion(output, target, task)
            # # 2025.01.21
            # if self.task_count > 0 and self.model_optimizer.switch == False:
            #     fa = self.model.features_last(inputs)
            #     fb = self.pre_model2.features_last(inputs)
            #     loss += (fa - fb).pow(2).mean()
            acc = accumulate_acc(output, target, task, acc)
            self.model_optimizer.zero_grad()

            if len(self.regularization_terms) > 0:
                # Calculate the reg_loss only when the regularization_terms exists
                if self.model_optimizer.switch == False:
                    reg_loss = self.reg_loss()
                    if self.task_count < 10:
                        loss += self.config['reg_coef'] * reg_loss
                    else:
                        loss += 0.5 * self.config['reg_coef'] * reg_loss
                else:
                    reg_loss = self.reg_loss()
                    loss += self.config['reg_coef'] * reg_loss

            loss.backward(retain_graph=False)
            self.model_optimizer.step()
            self.model_optimizer.zero_grad()
            self.model.zero_grad()

            batch_time.update(time.time() - end)
            end = time.time()

            losses.update(loss, inputs.size(0))
            if self.args.debug:
                print('\033[31m' + 'debug' + '\033[0m')
                break

            if self.dream_dataloader is not None and count_idx%(3*len(self.tasknames))==0:
                for inputs, target, task in tqdm(self.dream_dataloader):
                    data_time.update(time.time() - end)  # measure data loading time
                    if self.config['gpu']:
                        inputs = inputs.cuda()
                        target = target.cuda()
                    output = self.model.forward(inputs)
                    loss = self.dream_cross_entropy(output, target, task)
                    acc = accumulate_acc(output, target, task, acc)
                    self.model_optimizer.zero_grad()
                    loss.backward(retain_graph=False)

                    self.model_optimizer.step()
                    self.model_optimizer.zero_grad()
                    self.model.zero_grad()
        self.log(' * Train Acc {acc.avg:.3f}'.format(acc=acc))

        # if self.dream_dataloader is not None:
        #     for inputs, target, task in tqdm(self.dream_dataloader):
        #         data_time.update(time.time() - end)  # measure data loading time
        #         if self.config['gpu']:
        #             inputs = inputs.cuda()
        #             target = target.cuda()
        #         output = self.model.forward(inputs)
        #         loss = self.dream_cross_entropy(output, target, task)
        #         acc = accumulate_acc(output, target, task, acc)
        #         self.model_optimizer.zero_grad()
        #         loss.backward(retain_graph=False)
        #
        #         self.model_optimizer.step()
        #         self.model_optimizer.zero_grad()
        #         self.model.zero_grad()

        return losses.avg, acc.avg


    def dream_cross_entropy(self, preds, targets, tasks):
        # The inputs and targets could come from single task or a mix of tasks
        # The network always makes the predictions with all its heads
        # The criterion will match the head and task to calculate the loss

        loss = 0
        for name in self.tasknames:
            inds=tasks==(float(name)-1)
            taskoutput=preds[name][inds]
            tasktarget=targets[inds]
            if inds.sum()>0:
                print(taskoutput.shape,tasktarget.shape)
                loss += self.kld_loss(self.log_softmax(taskoutput), self.softmax(tasktarget.detach())) * inds.sum()
            else:
                loss+=0*taskoutput.sum()
        loss /= len(targets)

        return loss

    def validation(self, test_loader, ifprint=True):
        '''can be replaced'''
        # This function doesn't distinguish tasks.

        batch_timer = Timer()
        val_acc = AverageMeter()
        losses = AverageMeter()
        batch_timer.tic()

        # old_state_dict=deepcopy(self.model.state_dict())
        self.model.eval()
        for i, (inputs, target, task) in enumerate(test_loader):

            if self.config['gpu']:
                with torch.no_grad():
                    inputs = inputs.cuda()
                    target = target.cuda()

                    output = self.model.forward(inputs)
                    loss = self.criterion(output, target, task, regularization=False)
            losses.update(loss, inputs.size(0))
            for t in output.keys():
                output[t] = output[t].detach()
            # Summarize the performance of all tasks, or 1 task, depends on dataloader.
            # Calculated by total number of data.
            val_acc = accumulate_acc(output, target, task, val_acc)
        if ifprint:
            self.log(' * Val Acc {acc.avg:.3f}, Total time {time:.2f}'
                     .format(acc=val_acc, time=batch_timer.toc()))
            self.log(' * Val loss {loss.avg:.3f}, Total time {time:.2f}'
                     .format(loss=losses, time=batch_timer.toc()))

        # for key in old_state_dict.keys():
        #     print(key,torch.sum(abs(old_state_dict[key]-self.model.state_dict()[key])))
        # exit()
        return val_acc.avg

    def validation_tmp(self, model,test_loader, ifprint=True):
        '''can be replaced'''
        # This function doesn't distinguish tasks.

        batch_timer = Timer()
        val_acc = AverageMeter()
        losses = AverageMeter()
        batch_timer.tic()

        # self.hypermodel.eval()
        model.eval()

        for i, (inputs, target, task) in enumerate(test_loader):

            if self.config['gpu']:
                with torch.no_grad():
                    inputs = inputs.cuda()
                    target = target.cuda()

                    output = model.forward(inputs)
                    loss = self.criterion(
                        output, target, task, regularization=False)
            losses.update(loss, inputs.size(0))
            for t in output.keys():
                output[t] = output[t].detach()
            # Summarize the performance of all tasks, or 1 task, depends on dataloader.
            # Calculated by total number of data.
            val_acc = accumulate_acc(output, target, task, val_acc)
        if ifprint:
            self.log(' * Val Acc {acc.avg:.3f}, Total time {time:.2f}'
                     .format(acc=val_acc, time=batch_timer.toc()))
            self.log(' * Val loss {loss.avg:.3f}, Total time {time:.2f}'
                     .format(loss=losses, time=batch_timer.toc()))
        return val_acc.avg
    # def criterion(self, preds, targets, tasks):
    #     loss = self.cross_entropy(preds, targets, tasks)
    #     return loss

    def criterion(self, preds, targets, tasks, regularization=True):
        '''can be replaced'''
        loss = self.cross_entropy(preds, targets, tasks)
        # if regularization and len(self.regularization_terms) > 0:
        #     # Calculate the reg_loss only when the regularization_terms exists
        #     reg_loss = self.reg_loss()
        #     if self.model_optimizer.switch==False:
        #         loss += self.config['reg_coef'] *5* reg_loss
        #     else:
        #         loss += self.config['reg_coef'] * reg_loss
        return loss

    def cross_entropy(self, preds, targets, tasks):
        '''can be replaced'''
        # The inputs and targets could come from single task or a mix of tasks
        # The network always makes the predictions with all its heads
        # The criterion will match the head and task to calculate the loss
        if self.multihead:
            loss = 0
            for t, t_preds in preds.items():
                # The index of inputs that matched specific task
                inds = [i for i in range(len(tasks)) if tasks[i] == t]
                if len(inds) > 0:
                    t_preds = t_preds[inds]
                    t_target = targets[inds]
                    # restore the loss from average
                    loss += self.criterion_fn(t_preds, t_target) * len(inds)
            # Average the total loss by the mini-batch size
            loss /= len(targets)
        else:
            pred = preds['All']
            if isinstance(self.valid_out_dim,
                          int):  # (Not 'ALL') Mask out the outputs of unseen classes for incremental class scenario
                pred = preds['All'][:, :self.valid_out_dim]
            loss = self.criterion_fn(pred, targets)
        return loss

    def _retrieve_grad(self, model):
        '''
        get the gradient of the parameters of the network with specific
        objective

        output:
        - grad: a list of the gradient of the parameters
        - shape: a list of the shape of the parameters
        - has_grad: a list of mask represent whether the parameter has gradient
        '''

        for n, p in model.named_parameters():
            # if p.grad is None: continue
            # tackle the multi-head scenario
            if p.grad is None:
                continue
            if not self.Grad_Dict.__contains__(p):
                self.Grad_Dict[p] = p.grad.detach()
            else:
                self.Grad_Dict[p] = self.Grad_Dict[p] + p.grad.detach()

        return

    def _retrieve_grad(self, model):
        '''
        get the gradient of the parameters of the network with specific
        objective

        output:
        - grad: a list of the gradient of the parameters
        - shape: a list of the shape of the parameters
        - has_grad: a list of mask represent whether the parameter has gradient
        '''

        for n, p in model.named_parameters():
            # if p.grad is None: continue
            # tackle the multi-head scenario
            if p.grad is None:
                continue
            if not self.Grad_Dict.__contains__(p):
                self.Grad_Dict[p] = p.grad.detach()
            else:
                self.Grad_Dict[p] = self.Grad_Dict[p] + p.grad.detach()

        return

    def _retrieve_grad_dif(self, model):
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
        for n, p in model.named_parameters():
            # if p.grad is None: continue
            # tackle the multi-head scenario
            if p.grad is None:
                # Grad_Dict[n] = torch.zeros_like(p).to(p.device)
                continue
            # if p.dim()<2:
            #     # Grad_Dict[n] = torch.zeros_like(p).to(p.device)
            #     continue
            Grad_Dict[n] = abs(p.grad)
        return Grad_Dict

    def record_grad(self, module, grad_input, grad_output):
        '''backward hook'''

        if grad_output[0] is not None:
            # print(module.weight.shape, grad_output[0].shape)
            # assert (module.weight is not None)
            if not self.Grad_Dict.__contains__(module.weight):
                self.Grad_Dict[module.weight] = abs(torch.mean(grad_output[0].detach(), dim=0))
            else:
                # alpha=0.9
                # print(self.Grad_Dict[module.weight].shape,grad_output[0].shape)
                self.Grad_Dict[module.weight] = self.Grad_Dict[module.weight] + abs(
                    torch.mean(grad_output[0].detach(), dim=0))

    def record_feature(self, module, fea_in, fea_out):
        self.Feature_Dict[module.weight] = fea_in[0]
        return None

    def record_grad_computeConv(self, module, grad_input, grad_output):
        '''backward hook'''
        if grad_output[0] is not None:
            grad_in = torch.mean(grad_output[0].detach(), dim=0)
            if isinstance(module, nn.Linear):
                # print(grad_in.shape)
                # print(grad_output[0].shape)
                # print(module.weight.shape)
                # print(self.Feature_Dict[module.weight].shape)
                if grad_output[0].dim() == 2:
                    # grad_in = torch.mean(grad_output[0].detach(), dim=0,keepdim=True).transpose(1, 0)
                    # self.update_cov_gradient(torch.mean(self.Feature_Dict[module.weight].float(), dim=0, keepdim=True), grad_in,
                    #                          module.weight)
                    grad_in = grad_output[0].detach().transpose(1, 0)
                    self.update_cov_gradient(self.Feature_Dict[module.weight].float(),
                                             grad_in,
                                             module.weight)
                else:
                    grad_in = torch.mean(grad_output[0].detach(), dim=1).transpose(1, 0)
                    self.update_cov_gradient(torch.mean(self.Feature_Dict[module.weight].float(), 1, False), grad_in,
                                             module.weight)
            elif isinstance(module, nn.Conv2d):
                kernel_size = module.kernel_size
                stride = module.stride
                padding = module.padding

                fea_in_ = F.unfold(torch.mean(self.Feature_Dict[module.weight], 0, True), kernel_size=kernel_size,
                                   padding=padding, stride=stride,
                                   dilation=module.dilation)  # 1 (c_i*k) c_o*n
                fea_in_ = fea_in_.permute(0, 2, 1)  # 1 c_o*n (c_i*k)
                fea_in_ = fea_in_.reshape(-1, fea_in_.shape[-1])
                # print(module.weight.shape, fea_in_.shape)
                self.update_cov_gradient(fea_in_, grad_in, module.weight)

            elif isinstance(module, nn.ConvTranspose2d):
                kernel_size = module.kernel_size
                stride = module.stride
                padding = module.padding
                weightshape = module.weight.shape

                fea_in_ = F.unfold(torch.mean(self.Feature_Dict[module.weight], 0, True), kernel_size=kernel_size,
                                   padding=padding, stride=stride,
                                   dilation=module.dilation)  # 1 (c_i*k) c_o*n
                fea_in_ = fea_in_.permute(0, 2, 1)  # 1 c_o*n (c_i*k)
                # print(weightshape,fea_in_.shape)
                fea_in_ = fea_in_.reshape(-1, fea_in_.shape[-1])
                # print(fea_in_.shape)
                self.update_cov_gradient(fea_in_, grad_in, module.weight)
                self.record_transpose[module.weight] = 1
                # print(self.fea_in[module.weight].shape)
        else:

            if isinstance(module, nn.Linear):
                self.update_cov_gradient(torch.mean(self.Feature_Dict[module.weight], 0, True), None, module.weight)

            elif isinstance(module, nn.Conv2d):
                kernel_size = module.kernel_size
                stride = module.stride
                padding = module.padding

                fea_in_ = F.unfold(torch.mean(self.Feature_Dict[module.weight], 0, True), kernel_size=kernel_size,
                                   padding=padding, stride=stride,
                                   dilation=module.dilation)  # 1 (c_i*k) c_o*n
                fea_in_ = fea_in_.permute(0, 2, 1)  # 1 c_o*n (c_i*k)
                fea_in_ = fea_in_.reshape(-1, fea_in_.shape[-1])
                # print(module.weight.shape, fea_in_.shape)
                self.update_cov_gradient(fea_in_, None, module.weight)

            elif isinstance(module, nn.ConvTranspose2d):
                kernel_size = module.kernel_size
                stride = module.stride
                padding = module.padding
                weightshape = module.weight.shape

                fea_in_ = F.unfold(torch.mean(self.Feature_Dict[module.weight], 0, True), kernel_size=kernel_size,
                                   padding=padding, stride=stride,
                                   dilation=module.dilation)  # 1 (c_i*k) c_o*n
                fea_in_ = fea_in_.permute(0, 2, 1)  # 1 c_o*n (c_i*k)
                # print(weightshape,fea_in_.shape)
                fea_in_ = fea_in_.reshape(-1, fea_in_.shape[-1])
                # print(fea_in_.shape)
                self.update_cov_gradient(fea_in_, None, module.weight)
                self.record_transpose[module.weight] = 1
                # print(self.fea_in[module.weight].shape)
        torch.cuda.empty_cache()
        return None

    def compute_cov(self, module, fea_in, fea_out):
        if isinstance(module, nn.Linear):
            self.update_cov(torch.mean(fea_in[0], 0, True), module.weight)

        elif isinstance(module, nn.Conv2d):
            kernel_size = module.kernel_size
            stride = module.stride
            padding = module.padding

            fea_in_ = F.unfold(torch.mean(fea_in[0], 0, True), kernel_size=kernel_size, padding=padding, stride=stride,
                               dilation=module.dilation)  # 1 (c_i*k) c_o*n
            fea_in_ = fea_in_.permute(0, 2, 1)  # 1 c_o*n (c_i*k)
            fea_in_ = fea_in_.reshape(-1, fea_in_.shape[-1])
            # print(module.weight.shape, fea_in_.shape)
            self.update_cov(fea_in_, module.weight)

        elif isinstance(module, nn.ConvTranspose2d):
            kernel_size = module.kernel_size
            stride = module.stride
            padding = module.padding
            weightshape = module.weight.shape

            fea_in_ = F.unfold(torch.mean(fea_in[0], 0, True), kernel_size=kernel_size, padding=padding, stride=stride,
                               dilation=module.dilation)  # 1 (c_i*k) c_o*n
            fea_in_ = fea_in_.permute(0, 2, 1)  # 1 c_o*n (c_i*k)
            # print(weightshape,fea_in_.shape)
            fea_in_ = fea_in_.reshape(-1, fea_in_.shape[-1])
            # print(fea_in_.shape)
            self.update_cov(fea_in_, module.weight)
            self.record_transpose[module.weight] = 1
            # print(self.fea_in[module.weight].shape)

        torch.cuda.empty_cache()
        return None

    @torch.no_grad
    def update_cov_gradient(self, fea_in, grad, k):
        # if fea_in.shape[1]<10000:
        cov = torch.mm(fea_in.transpose(0, 1), fea_in)
        if len(self.fea_in[k]) == 0:
            self.fea_in[k] = cov
            # self.recording_fea_cache[k] = fea_in
        else:
            self.fea_in[k] = self.fea_in[k] + cov
            # self.recording_fea_cache[k] = fea_in + self.recording_fea_cache[k]

        del cov

        if grad is not None:
            Transfermatrix = fea_in.transpose(1, 0) @ (
                grad.view(grad.shape[0], -1)).transpose(1, 0)
            # cov=torch.mm(Transfermatrix,Transfermatrix.transpose(1,0))
            if len(self.fea_in_backward[k]) == 0:
                self.fea_in_backward[k] = Transfermatrix
            else:
                self.fea_in_backward[k] = Transfermatrix + self.fea_in_backward[k]

    def update_cov(self, fea_in, k):
        cov = torch.mm(fea_in.transpose(0, 1), fea_in)
        if len(self.fea_in[k]) == 0:
            self.fea_in[k] = cov
            # self.recording_fea_cache[k] = fea_in
        else:
            self.fea_in[k] = self.fea_in[k] + cov
            # self.recording_fea_cache[k] = fea_in + self.recording_fea_cache[k]

        del cov

        if self.Grad_Dict.__contains__(k):
            Transfermatrix = fea_in.transpose(1, 0) @ abs(
                self.Grad_Dict[k].view(self.Grad_Dict[k].shape[0], -1)).transpose(1, 0)
            # if len(self.fea_in_backward[k]) == 0:
            # self.fea_in_backward[k] = Transfermatrix

            # cov = torch.mm(Transfermatrix.transpose(1, 0),Transfermatrix)
            if len(self.fea_in_backward[k]) == 0:
                self.fea_in_backward[k] = Transfermatrix
            else:
                self.fea_in_backward[k] = Transfermatrix + self.fea_in_backward[k]

            del Transfermatrix
    def after_train(self, train_loader, train_loader_noshuffle):
        self.task_count += 1
        if self.task_count < self.num_task:
            if self.reset_model_optimizer:  # Reset model optimizer before learning each task
                self.log('Classifier Optimizer is reset!(after train),taskcount:{}'.format(self.task_count))
                # print(len(self.model_optimizer.eigens))
                # exit(0)
                if self.task_count > 1:
                    print("------------reloading previous null space--------------")
                    print(len(self.model_optimizer.eigens))
                    assert len(self.model_optimizer.eigens) > 0
                    old_eigens = deepcopy(self.model_optimizer.eigens)
                self.init_model_optimizer()
                if self.task_count > 1:
                    self.model_optimizer.get_previouseigens_reloading(old_eigens)
                    del old_eigens
                    assert len(self.model_optimizer.eigens) > 0
                self.model.zero_grad()
                # '''adding the parameters that using the NSP'''

            self.update_optim_transforms_strict(train_loader, train_loader_noshuffle)
            # self.update_optim_transforms_strict(train_loader, train_loader_noshuffle)
            print("length of eigens:{}".format(len(self.model_optimizer.eigens)))
            # exit(0)
            if self.reg_params and False:
                if len(self.regularization_terms) == 0:
                    self.regularization_terms = {'importance': defaultdict(
                        list), 'task_param': defaultdict(list)}
                importance = self.calculate_importance(train_loader)
                for n, p in self.reg_params.items():
                    self.regularization_terms['importance'][n].append(
                        importance[n].unsqueeze(0))
                    self.regularization_terms['task_param'][n].append(
                        p.unsqueeze(0).clone().detach())

    def after_train_updateewc(self, train_loader, train_loader_noshuffle):
        # if self.reg_params:
        #     # if len(self.regularization_terms) == 0:
        #     #     self.regularization_terms_temp = {'importance': defaultdict(
        #     #         list), 'task_param': defaultdict(list)}
        #     # self.regularization_terms_temp = {'importance': defaultdict(
        #     #     list), 'task_param': defaultdict(list)}
        #
        #     importance = self.calculate_importance(train_loader)
        #     for n, p in self.reg_params.items():
        #         self.regularization_terms_temp['importance'][n]=(
        #             importance[n].unsqueeze(0))
        #         self.regularization_terms_temp['task_param'][n]=(
        #             p.unsqueeze(0).clone().detach())
        if self.reg_params:
            if len(self.regularization_terms) == 0:
                self.regularization_terms = {'importance': defaultdict(
                    list), 'task_param': defaultdict(list)}
            importance = self.calculate_importance(train_loader)
            for n, p in self.reg_params.items():
                self.regularization_terms['importance'][n].append(
                    importance[n].unsqueeze(0))
                self.regularization_terms['task_param'][n].append(
                    p.unsqueeze(0).clone().detach())

    def update_optim_transforms(self, train_loader, train_loader_noshuffle):
        # modules = [m for n, m in self.model.named_modules() if hasattr(
        #     m, 'weight') and not bool(re.match('last', n)) and not bool(isinstance(m, nn.BatchNorm2d)) and not bool(isinstance(m, nn.GroupNorm))]
        modules = [m for n, m in self.model.named_modules() if hasattr(
            m, 'weight') and not bool(re.match('last', n)) ]

        handles = []
        for m in modules:
            handles.append(m.register_backward_hook(hook=self.record_grad))

        self.model.eval()
        for i, (inputs, target, task) in enumerate(train_loader_noshuffle):
            if self.config['gpu']:
                inputs = inputs.cuda()
                target = target.cuda()
            preds = self.model.forward(inputs)
            # pass

            loss = 0
            loss += self.criterion(preds, target, task, regularization=False)* inputs.shape[0]
            # loss += self.criterion_fn(preds, target) * inputs.shape[0]
            loss /= len(target)
            self.model.zero_grad()
            loss.backward()
            self.model.zero_grad(set_to_none=True)

        for h in handles:
            h.remove()

        for m in modules:
            handles.append(m.register_forward_hook(hook=self.compute_cov))
        with torch.no_grad():
            for i, (inputs, target, task) in enumerate(train_loader):
                if self.config['gpu']:
                    inputs = inputs.cuda()
                self.model.forward(inputs)

            # if self.task_count > 1:
            #     print("here!!!!!!!!!")
            #     self.model_optimizer.get_eigens_adavanced(self.fea_in, self.fea_in_backward, self.fea_in_old,
            #                                               self.fea_in_backward_old, self.old_eigens)
            #     self.model_optimizer.get_transforms_concatprevious()
            # else:
            self.model_optimizer.get_eigens(self.fea_in, self.fea_in_backward)
            self.model_optimizer.get_transforms()
            # -------------------------------无用显存占用--------------------------------------------------------
            # 用完协方差矩阵后立刻清空，避免跨 task 常驻在显存里
            self.fea_in.clear()
            self.fea_in_backward.clear()
            # for keys in self.fea_in.keys():
            #     if self.fea_in_old.__contains__(keys):
            #         self.fea_in_old[keys] = (self.fea_in[keys] + self.fea_in_old[keys])
            #     else:
            #         self.fea_in_old[keys] = (self.fea_in[keys])
            #
            # for keys in self.fea_in_backward.keys():
            #     if self.fea_in_backward_old.__contains__(keys):
            #         self.fea_in_backward_old[keys] = (self.fea_in_backward[keys] + self.fea_in_backward_old[keys])
            #     else:
            #         self.fea_in_backward_old[keys] = (self.fea_in_backward[keys])

        for h in handles:
            h.remove()
        torch.cuda.empty_cache()


    def update_optim_transforms_strict(self, train_loader, train_loader_noshuffle):
        modules = []
        # for n, m in self.model.named_modules():
        #     if hasattr(m, 'weight') and not isinstance(m, nn.BCEWithLogitsLoss) and not isinstance(m,
        #                                                                                            nn.LayerNorm) and not isinstance(
        #         m, nn.Embedding) and not re.search("last", n) and not re.search("pooler", n):
        #         modules.append(m)
        #         print(n)

        for n, m in self.model.named_modules():
            if hasattr(m, 'weight') and not isinstance(m, nn.BCEWithLogitsLoss) and not isinstance(m,
                                                                                                   nn.LayerNorm) and not isinstance(
                m, nn.Embedding) and not re.search("pooler", n):
                modules.append(m)
                # print(n)

        handles = []
        for m in modules:
            handles.append(m.register_backward_hook(hook=self.record_grad_computeConv))
        for m in modules:
            handles.append(m.register_forward_hook(hook=self.record_feature))

        self.model.eval()
        for i, (inputs, target, task) in enumerate(train_loader_noshuffle):
            if self.config['gpu']:
                inputs = inputs.cuda()
                target = target.cuda()
            preds = self.model.forward(inputs)
            # pass

            loss = 0
            loss += self.criterion(preds, target, task, regularization=False) * inputs.shape[0]
            loss /= len(target)
            self.model.zero_grad()
            loss.backward()
            self.model.zero_grad()

        for h in handles:
            h.remove()

        #
        # if self.task_count > 1:
        #     print("here!!!!!!!!!")
        #     self.model_optimizer.get_eigens_adavanced(self.fea_in, self.fea_in_backward, self.fea_in_old,
        #                                               self.fea_in_backward_old, self.old_eigens)
        #     self.model_optimizer.get_transforms_concatprevious()
        # else:
        self.model_optimizer.get_eigens(self.fea_in, self.fea_in_backward)
        self.model_optimizer.get_transforms()
        # -------------------------------无用显存占用--------------------------------------------------------
        # 用完协方差矩阵后立刻清空，避免跨 task 常驻在显存里
        self.fea_in.clear()
        self.fea_in_backward.clear()
        # for keys in self.fea_in.keys():
        #     if self.fea_in_old.__contains__(keys):
        #         self.fea_in_old[keys] = (self.fea_in[keys] + self.fea_in_old[keys])
        #     else:
        #         self.fea_in_old[keys] = (self.fea_in[keys])

        # for keys in self.fea_in_backward.keys():
        #     if self.fea_in_backward_old.__contains__(keys):
        #         self.fea_in_backward_old[keys] = (self.fea_in_backward[keys] + self.fea_in_backward_old[keys])
        #     else:
        #         self.fea_in_backward_old[keys] = (self.fea_in_backward[keys])

        for h in handles:
            h.remove()
        torch.cuda.empty_cache()

    def calculate_importance(self, dataloader):
        self.log('computing EWC')
        importance = {}
        for n, p in self.reg_params.items():
            importance[n] = p.clone().detach().fill_(0)

        mode = self.model.training
        self.model.eval()
        for _, (inputs, targets, task) in enumerate(dataloader):
            if self.config['gpu']:
                inputs = inputs.cuda()
                targets = targets.cuda()

            output = self.model.forward(inputs)

            if self.empFI:
                ind = targets
            else:
                task_name = task[0] if self.multihead else 'ALL'
                pred = output[task_name] if not isinstance(self.valid_out_dim, int) else output[task_name][:,
                                                                                         :self.valid_out_dim]
                ind = pred.max(1)[1].flatten()

            loss = self.criterion(output, ind, task, regularization=False)
            self.model.zero_grad()
            loss.backward()
            with torch.no_grad():
                for n, p in importance.items():
                    if self.reg_params[n].grad is not None:
                        p += ((self.reg_params[n].grad ** 2)
                              * len(inputs) / len(dataloader))

        self.model.train(mode=mode)
        return importance

    def reg_loss(self):
        self.reg_step += 1
        reg_loss = 0
        for n, p in self.reg_params.items():
            importance = torch.cat(self.regularization_terms['importance'][n], dim=0).detach()

            # importance_,_=torch.max(importance, dim=0,keepdim=False)
            old_params = torch.cat(self.regularization_terms['task_param'][n], dim=0).detach()
            new_params = p.unsqueeze(0).expand(old_params.shape)
            reg_loss += (importance * (new_params - old_params) ** 2).sum()

        # self.summarywritter.add_scalar(
        #     'reg_loss', reg_loss, self.reg_step)
        return reg_loss

    def reg_loss_temp(self):
        # self.reg_step += 1
        reg_loss = 0
        for n, p in self.reg_params.items():
            # importance = torch.cat(self.regularization_terms['importance'][n], dim=0).detach()
            importance = self.regularization_terms_temp['importance'][n]
            # importance_,_=torch.max(importance, dim=0,keepdim=False)
            old_params = self.regularization_terms_temp['task_param'][n].detach()
            new_params = p
            reg_loss += (importance * (new_params - old_params) ** 2).sum()

        # self.summarywritter.add_scalar(
        #     'reg_loss', reg_loss, self.reg_step)
        return reg_loss
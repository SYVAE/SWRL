import os.path

import torch
import torch.nn as nn
import numpy as np
import time
from copy import deepcopy
from A1_CLmethod.DifUpdate import *
import matplotlib.pyplot as plt
from A1_CLmethod.Train_utils import AverageMeter
from A1_CLmethod.Train_utils import accuracy
from A1_CLmethod.DRMGF import Meta_fusion_weights
from collections import defaultdict
'''metaGrad'''
EPS=1e-10

class MFweights_list(nn.Module):
    def __init__(self, model, previous_task,currentask,IMAGE_SIZE,SCALINGvalue=0.01):
        super(MFweights_list, self).__init__()
        self.weightlist = nn.ModuleList()
        self.scalinglist=nn.ModuleList()
        from collections import OrderedDict
        self.totalsharedlist=OrderedDict()
        for i in [previous_task,currentask]:
            self.weightlist.append(Meta_fusion_weights(model, depth=i,SCALINGvalue=0,Markov=True))
            self.scalinglist.append(Meta_fusion_weights(model, SCALINGvalue,depth=i, SCALING=True,Markov=True))

        for name,p in model.named_parameters():
            count = 0
            for i in range(0, 2):
                if self.weightlist[i].forwardlist.__contains__(name) and getattr(self.weightlist[i], name.replace(".", "#")).w is not None:
                    count+=1

            if count==2:
                self.totalsharedlist[name]=1


class Feature_recording():
    def __init__(self,model,task=None):
        super(Feature_recording, self).__init__()
        self.fea_in=defaultdict(dict)
        self.model=model
        self.task=task
        self.modules=[]
        self.hooklist=[]
        self.register_hook()

    def register_hook(self):
        for n, m in self.model.named_modules():
            if isinstance(m, nn.Conv2d):
                self.modules.append(m)

        for m in self.modules:
            self.hooklist.append(m.register_forward_hook(self.compute_mean))
    def close_hook(self):
        for h in self.hooklist:
            h.remove()

    def compute_mean(self,module, fea_in, fea_out):
        if fea_out[0].dim()==3:
            batchmean=torch.relu(fea_out[0])
            c,h,w=batchmean.shape
            meanoutputfeature=torch.mean(batchmean.view(c,-1),dim=1)
            self.fea_in[module.weight]=meanoutputfeature
        else:
            batchmean = torch.relu(fea_out[0])
            self.fea_in[module.weight] = batchmean
        torch.cuda.empty_cache()
        return None

class MetaGrad_MF():
    def __init__(self,paraoptim, temperature,stepSheduler_fusion, tasknum,tasknames, criterion, meta_Optimizer, inneriteration, args,
                 reduction='mean',recording_epochlevelacc=False,agent=None,val_loader=None,recording_epochlevelacclist=None,recording_epochlevelacclistold=None,val_loader_old=None):
        self._reduction =  reduction
        print("metaGF: modified by sy...")
        time.sleep(1)
        self.temperature = temperature
        self.sheduler=stepSheduler_fusion
        self.tasknum = tasknum
        self.criterion = criterion
        self.meta_weightOPtmizer = meta_Optimizer
        self.paraoptim=paraoptim
        self.tau = 0.01
        self.inner_iteration = inneriteration
        self.args = args
        self.eps=1e-30
        self.tasknames=tasknames
        self.kld_loss = nn.KLDivLoss().cuda()
        self.ce_loss = nn.CrossEntropyLoss().cuda()
        self.log_softmax = nn.LogSoftmax(dim=1).cuda()
        self.softmax = nn.Softmax(dim=1).cuda()
        self.beta=0.5

        '''12.17'''
        self.recording_epochlevelacc=recording_epochlevelacc
        self.agent=agent
        self.val_loader=val_loader
        self.val_loader_old = val_loader_old
        self.recording_epochlevelacclist=recording_epochlevelacclist
        self.recording_epochlevelacclistold=recording_epochlevelacclistold


        '''20250107'''
        # self.model1=deepcopy(agent.model)
        # self.model1.load_state_dict(agent.state_dictlist[0])
        # self.model2=deepcopy(agent.model)
        # self.model2.load_state_dict(agent.state_dictlist[1])
        return

    def pc_backward_two(self, modelist, oldmodel, weightmodel, dataloader, globalepoch,agent,tasklist,Grad_Dict1,Grad_Dict2,dataloader_mixed=None):
        '''
        calculate the gradient of the parameters

        input:
        - objectives: a list of objectives
        '''

        Grad_Dictlist = self._pack_grad_two(modelist, oldmodel, weightmodel,tasklist)
        print('>>>>adapting')
        # self.fusing_bn_two(oldmodel,agent,tasklist)
        final_state = self.adapt_model_two(modelist,oldmodel, weightmodel, Grad_Dictlist, dataloader, globalepoch,tasklist,Grad_Dict1,Grad_Dict2,dataloader_mixed)

        return final_state

    def _pack_grad_two(self, modelist, oldmodel, weightmodel,tasklist):
        '''
        pack the gradient of the parameters of the network for each objective

        output:
        - grad: a list of the gradient of the parameters
        - shape: a list of the shape of the parameters
        - has_grad: a list of mask represent whether the parameter has gradient
        '''
        Grad_Dictlist = []
        normlist=[]
        for idx in range(0,len(self.tasknames)):
            if idx not in tasklist:
                Grad_Dictlist.append(None)
                continue
            tmpmodel = modelist[idx]
            Grad_Dict = self._retrieve_grad(tmpmodel, oldmodel, idx, weightmodel)
            Grad_Dictlist.append(Grad_Dict)


            # norm=0
            # for key in Grad_Dict.keys():
            #     norm+=Grad_Dict[key].norm()
            # print(norm)
        ###-------Debug------######
        # with torch.no_grad():
        #     self.visualize_conflictmap(oldmodel,Grad_Dictlist)

        return Grad_Dictlist


    def cross_entropy(self, preds, targets, tasks):
        # The inputs and targets could come from single task or a mix of tasks
        # The network always makes the predictions with all its heads
        # The criterion will match the head and task to calculate the loss

        loss = 0
        for name in self.tasknames:
            # if (float(name)-1)<1:
            #     continue
            inds=tasks==(float(name)-1)
            taskoutput=preds[name][inds]
            tasktarget=targets[inds]
            if inds.sum()>0:
                # '''real datasets'''
                # try:
                #     loss += self.criterion(taskoutput, tasktarget.squeeze()) * inds.sum()
                #     # print(name)
                # except:
                #     warnings.warn("Expected input batch_size (1) to match target batch_size (0).")

                # '''dream'''
                print(taskoutput.shape,tasktarget.shape)
                loss += self.kld_loss(self.log_softmax(taskoutput), self.softmax(tasktarget.detach())) * inds.sum()
                # loss += torch.nn.functional.huber_loss(taskoutput, tasktarget.detach()) * inds.sum()
            else:
                loss+=0*taskoutput.sum()
        # for name in self.tasknames:
        #     inds = tasks == (float(name) - 1)
        #     taskoutput = preds[name][inds]
        #     if inds.sum() > 0:
        #         tasktarget = targets[inds]
        #         _, pred = tasktarget.topk(1, 1, True, True)
        #         pred = pred.squeeze()
        #         loss =loss+ torch.nn.functional.cross_entropy(taskoutput, pred)* inds.sum()
        #     else:
        #         print("here")
        # Average the total loss by the mini-batch size
        loss /= len(targets)

        return loss

    def expand(self, w, grad):
        if grad.dim() >= 2:
            outc, inc = w.size()
            if grad.dim() == 2:
                pass
            elif grad.dim() == 4:
                w = w.view(outc, inc, 1, 1)
            w_expand = w.expand_as(grad.detach())
        else:
            w_expand = w.squeeze()
        return w_expand

    def fitness(self, featurehook, base_vector1):
        torch.cuda.empty_cache()
        # print('''-------------recording the activation pattern about the dream-----------''')
        layers_activationlist = []
        for key in featurehook.fea_in.keys():
            normalization = featurehook.fea_in[key]
            normalization_forlist = normalization
            layers_activationlist.append(normalization_forlist)

        cosine1 = torch.nn.functional.cosine_similarity(torch.cat(layers_activationlist), base_vector1, dim=0)
        return cosine1

    def initial_activation_pattern(self,input_var, model, featurehook):
        model.eval()
        torch.cuda.empty_cache()
        # print('''-------------recording the activation pattern about the dream-----------''')
        with torch.no_grad():
                model.forward(input_var)
                layers_activationlist = []
                for key in featurehook.fea_in.keys():
                    normalization = featurehook.fea_in[key]
                    normalization_forlist = normalization
                    layers_activationlist.append(normalization_forlist.detach())
        return torch.cat(layers_activationlist)

    def adapt_model_two(self, modelist,model, weightmodel, Grad_Dictlist, dataloader, epoch,tasklist,Grad_Dict1,Grad_Dict2,dataloader_mixed):
        # switch to train mode
        loss = AverageMeter()
        self.meta_weightOPtmizer.zero_grad()


        top1, top5 = [], []
        losslist=[]
        for i in range(self.tasknum):
            top1.append(AverageMeter())
            top5.append(AverageMeter())

        for n,p in model.named_parameters():
            # if p.dim()==4:
            # if not n.__contains__('last'):
            p.requires_grad=False
        # featurehook1 = Feature_recording(self.model1)
        # featurehook2=Feature_recording(self.model2)

        # with torch.no_grad():
            # if self.recording_epochlevelacc:
            #     '''debug'''
            #     beta = self.beta
            #     tmpmodel = deepcopy(model)
            #     ans = deepcopy(self.agent.state_dictlist[0])
            #     for k in self.agent.state_dictlist[0].keys():
            #         ans[k] = self.agent.state_dictlist[0][k] + (
            #                     self.agent.state_dictlist[1][k] - self.agent.state_dictlist[0][k]) * beta  # Linear connector
            #     tmpmodel.load_state_dict(ans)
            #     del ans
            #     acc = self.agent.validation_tmp(tmpmodel, self.val_loader)
            #     self.recording_epochlevelacclist.append(acc)
            #     acc1 = self.agent.validation_tmp(tmpmodel, self.val_loader_old)
            #     self.recording_epochlevelacclistold.append(acc1)
            #     tmpmodel.cpu()
            #     del tmpmodel
            #     torch.cuda.empty_cache()
            #
            #
            #     tmpmodel = deepcopy(model)
            #     tmpmodel.eval()
            #     self.meta_fusingGradigent_two(tmpmodel, weightmodel, Grad_Dictlist, tasklist, Grad_Dict1, Grad_Dict2,
            #                                   ifdifupdating=True)
            #
            #     acc = self.agent.validation_tmp(tmpmodel, self.val_loader)
            #     self.recording_epochlevelacclist.append(acc)
            #     acc1 = self.agent.validation_tmp(tmpmodel, self.val_loader_old)
            #     self.recording_epochlevelacclistold.append(acc1)
            #     # print(self.recording_epochlevelacclistold)
            #     # print(self.recording_epochlevelacclist)
            #     # exit()
            #     tmpmodel.cpu()
            #     del tmpmodel
            #     torch.cuda.empty_cache()
        # rootpath = "/home/descfly/Users/sy/A0_BaseCL_new_transfer/tempmodel/80epoch-debugmeta_180_auxmax_0.2_usedreaminminibatch"
        for innerepoch in range(0,self.inner_iteration):
            losses = AverageMeter()
            top1, top5 = [], []
            losslist = []
            for i in range(self.tasknum):
                top1.append(AverageMeter())
                top5.append(AverageMeter())
            for i, (input, target,taskid) in enumerate(dataloader):
                print(input.shape)
                tmpmodel = deepcopy(model)
                tmpmodel.eval()
                target = target.cuda()
                input_var = torch.autograd.Variable(input).cuda()
                target_var = torch.autograd.Variable(target)
                '''1.calculating initial patterns'''
                # basevecot1 = self.initial_activation_pattern(input_var, self.model1, featurehook1)
                # basevecot2 = self.initial_activation_pattern(input_var, self.model2, featurehook2)
                self.meta_fusingGradigent_two(tmpmodel, weightmodel, Grad_Dictlist,tasklist,Grad_Dict1,Grad_Dict2, ifdifupdating=True)
                '''2. calculating patterns shift'''
                # featurehook = Feature_recording(tmpmodel)
                output = tmpmodel(input_var)
                # if taskid[0] < (len(self.tasknames)-1):
                #     # cosine_shift=1-self.fitness(featurehook,basevecot1)
                #     tmploss = 1*(1*self.cross_entropy(output, target_var, taskid)+1*cosine_shift)
                # else:
                #     # cosine_shift = 1 -  self.fitness(featurehook, basevecot2)
                #     tmploss = 1*(1*self.cross_entropy(output, target_var, taskid)+1*cosine_shift)
                tmploss = 1 * 1 * self.cross_entropy(output, target_var, taskid)
                self.meta_weightOPtmizer.zero_grad(set_to_none=True)
                # tmploss=self.cross_entropy(output,target_var,taskid)+cosine_shift
                # for n, p in weightmodel.named_parameters():
                #     print(n, p.requires_grad)
                #     if p.grad is not None:
                #         print(abs(p.grad).sum())
                # for n, p in weightmodel.named_parameters():
                #     print(n,p.requires_grad,p.grad)
                tmploss.backward()
                # for n,p in tmpmodel.named_parameters():
                #     if p.grad is not None:
                #         print(n,p.requires_grad,abs(p.grad).sum())
                # for n, p in weightmodel.named_parameters():
                #     if p.grad is not None:
                #         print(n,p.requires_grad,abs(p.grad).sum())
                # print(tmploss)
                # exit()
                self.meta_weightOPtmizer.step()
                self.meta_weightOPtmizer.zero_grad(set_to_none=True)
                # featurehook.close_hook()
                losses.update(tmploss.item())
                # if dataloader_mixed is not None:
                #     tmpmodel.train()
                #     with torch.no_grad():
                #         for i, (input, target, taskid) in enumerate(dataloader_mixed):
                #             input_var = torch.autograd.Variable(input).cuda()
                #             target_var = torch.autograd.Variable(target)
                #             tmpmodel(input_var)
                # '''UPDATING THE BN norm'''
                # for name in tmpmodel.state_dict():
                #     featurename = name.split('.')[-1]
                #     if featurename in ["running_mean", "running_var"]:
                #         a=0.5
                #         model.state_dict()[name].copy_(a*tmpmodel.state_dict()[name]+(1-a)*model.state_dict()[name])
                #     if featurename in ["num_batches_tracked"]:
                #         model.state_dict()[name].copy_(model.state_dict()[name]+1)

                self.agent.model.load_state_dict(tmpmodel.state_dict())
                # with torch.no_grad():
                    # if self.recording_epochlevelacc:
                    #     '''debug'''
                    #     # rootpath="/home/descfly/Users/sy/A0_BaseCL_new_transfer/tempmodel/80epoch-debugmeta_180_auxmax_0.1"
                    #     if os.path.exists(rootpath + "/recording_epochlevelacclist.npy"):
                    #         recording_epochlevelacclist_baseline=np.load(rootpath + "/recording_epochlevelacclist.npy")
                    #         recording_epochlevelacclistold_baseline = np.load(
                    #             rootpath+ "/recording_epochlevelacclistold.npy")
                    #     plt.figure(111)
                    #     plt.clf()
                    #     acc = self.agent.validation_tmp(self.agent.model, self.val_loader)
                    #     self.recording_epochlevelacclist.append(acc)
                    #     plt.plot(range(0, len(self.recording_epochlevelacclist)),
                    #              np.stack(self.recording_epochlevelacclist),
                    #              linestyle='--', marker='o',markersize=1,linewidth=2, color='r', label="neocortical")
                    #     if os.path.exists(rootpath):
                    #         plt.plot(range(0, len(recording_epochlevelacclist_baseline)),
                    #              np.stack(recording_epochlevelacclist_baseline),
                    #              linestyle='-',  linewidth=1, color='r', label="neocortical_baseline")
                    #
                    #     acc1 = self.agent.validation_tmp(self.agent.model, self.val_loader_old)
                    #     self.recording_epochlevelacclistold.append(acc1)
                    #
                    #     plt.plot(range(0, len(self.recording_epochlevelacclistold)),
                    #              np.stack(self.recording_epochlevelacclistold),
                    #              linestyle='--', marker='o', markersize=1,linewidth=2, color='b', label="neocortical_old")
                    #     if os.path.exists(rootpath + "/recording_epochlevelacclist.npy"):
                    #         plt.plot(range(0, len(recording_epochlevelacclistold_baseline)),
                    #              np.stack(recording_epochlevelacclistold_baseline),
                    #              linestyle='-', linewidth=1, color='b', label="neocortical_old_baseline")
                    #
                    #
                    #     np.save(self.args.save + "/recording_epochlevelacclist.npy", self.recording_epochlevelacclist)
                    #     np.save(self.args.save + "/recording_epochlevelacclistold.npy",
                    #             self.recording_epochlevelacclistold)
                    #     plt.legend()
                    #     plt.pause(0.01)
                    #     plt.savefig('meta{}.png'.format(len(self.tasknames)))
                    #     # print("old:", self.recording_epochlevelacclistold[-1])
                    #     # print("new:",self.recording_epochlevelacclist[-1])

                tmpmodel.cpu()
                del tmpmodel
                torch.cuda.empty_cache()
                #
                # losses.update(tmploss.detach().cpu())

                # print(torch.cuda.memory_allocated())
                with torch.no_grad():
                    for name in self.tasknames:
                        inds = taskid == (float(name) - 1)
                        taskoutput = output[name][inds].cpu()
                        tasktarget = target_var[inds].cpu()
                        _, pred = tasktarget.topk(1, 1, True, True)
                        pred = pred.squeeze()
                        if inds.sum() > 0:
                            try:
                                err1, err5 = accuracy(taskoutput.data, pred.data, topk=(1, 5))
                                top1[(int(name) - 1)].update(err1.item(), input.size(0))
                                top5[(int(name) - 1)].update(err5.item(), input.size(0))
                            except:
                                # print("no acc calculation..")
                                pass
            print("gpu:{} epoch{}:{}/{} ".format(int(torch.cuda.memory_allocated() / 1024 / 1024), innerepoch, i,
                                                 len(dataloader)) + 'Loss:{}\t'.format(losses.avg),"Err@1 {} {}\t".format((top1[tasklist[0]].avg), top1[tasklist[1]].avg))
            losslist.append(losses.avg)
            # self.sheduler.step()
            # plt.figure(111)
            # plt.clf()
            # plt.plot(range(0,len(losslist)),np.stack(losslist))
            # plt.pause(0.01)
            # plt.title("metafusionloss")
            # plt.savefig("fusionloss.png")
        # featurehook1.close_hook()
        # featurehook2.close_hook()
        self.meta_weightOPtmizer.step()
        # model.load_state_dict(final_state)
        # with torch.no_grad():
        #     self.meta_fusingGradigent_two(model, weightmodel, Grad_Dictlist,tasklist,Grad_Dict1,Grad_Dict2, ifdifupdating=False)
            # final_state=deepcopy(model.state_dict())
        ####stage 2 finetuning the filter
        paramlist=[]
        for n,p in self.agent.model.named_parameters():
            p.requires_grad=True
            paramlist.append(p)
        # Para_OPtimizer = torch.optim.Adam((model.parameters()), lr=1e-4)
        maxepoch=0
        Para_OPtimizer = torch.optim.Adam(paramlist, lr=1e-6)
        stepSheduler_fusion = torch.optim.lr_scheduler.MultiStepLR(Para_OPtimizer,
                                                                   [int(0.5 * maxepoch), int(0.75 * maxepoch)], gamma=0.1,
                                                                   last_epoch=-1)
        self.agent.model.eval()
        # for innerepoch in range(0,100):
        for innerepoch in range(0, maxepoch):
            for i, (input, target,taskid) in enumerate(dataloader_mixed):
                target = target.cuda()
                input_var = torch.autograd.Variable(input).cuda()
                target_var = torch.autograd.Variable(target)
                targetinputgrad=torch.zeros(input_var.size(),requires_grad=False).float().cuda()
                output = self.agent.model(input_var)
                Para_OPtimizer.zero_grad(set_to_none=True)
                tmploss=self.cross_entropy(output,target_var,taskid)
                # tmploss=1*tmploss+1000*self.measuring_dreamdistancev2(output, input_var,target_var, taskid, targetinputgrad)
                # print(tmploss,taskid)
                tmploss.backward()
                Para_OPtimizer.step()
                # stepSheduler_fusion.step()
                Para_OPtimizer.zero_grad(set_to_none=True)

                '''UPDATING THE BN norm'''

                losses.update(tmploss.detach().cpu())


                if i % 10 == 0:
                    with torch.no_grad():
                        if self.recording_epochlevelacc:
                            '''debug'''
                            # rootpath = "/home/descfly/Users/sy/A0_BaseCL_new_transfer/tempmodel/80epoch-debugmeta_180_auxmax_0.1"
                            if os.path.exists(rootpath + "/recording_epochlevelacclist.npy"):
                                recording_epochlevelacclist_baseline = np.load(
                                    rootpath + "/recording_epochlevelacclist.npy")
                                recording_epochlevelacclistold_baseline = np.load(
                                    rootpath + "/recording_epochlevelacclistold.npy")
                            plt.figure(111)
                            plt.clf()
                            acc = self.agent.validation_tmp(self.agent.model, self.val_loader)
                            self.recording_epochlevelacclist.append(acc)
                            plt.plot(range(0, len(self.recording_epochlevelacclist)),
                                     np.stack(self.recording_epochlevelacclist),
                                     linestyle='--', marker='o', markersize=1, linewidth=2, color='r',
                                     label="neocortical")
                            if os.path.exists(rootpath):
                                plt.plot(range(0, len(recording_epochlevelacclist_baseline)),
                                         np.stack(recording_epochlevelacclist_baseline),
                                         linestyle='-', linewidth=1, color='r', label="neocortical_baseline")

                            acc1 = self.agent.validation_tmp(self.agent.model, self.val_loader_old)
                            self.recording_epochlevelacclistold.append(acc1)

                            plt.plot(range(0, len(self.recording_epochlevelacclistold)),
                                     np.stack(self.recording_epochlevelacclistold),
                                     linestyle='--', marker='o', markersize=1, linewidth=2, color='b',
                                     label="neocortical_old")
                            if os.path.exists(rootpath + "/recording_epochlevelacclist.npy"):
                                plt.plot(range(0, len(recording_epochlevelacclistold_baseline)),
                                         np.stack(recording_epochlevelacclistold_baseline),
                                         linestyle='-', linewidth=1, color='b', label="neocortical_old_baseline")

                            np.save(self.args.save + "/recording_epochlevelacclist.npy",
                                    self.recording_epochlevelacclist)
                            np.save(self.args.save + "/recording_epochlevelacclistold.npy",
                                    self.recording_epochlevelacclistold)
                            plt.legend()
                            plt.pause(0.01)
                            plt.savefig('meta.png')
                            # print("old:", self.recording_epochlevelacclistold[-1])
                            # print("new:", self.recording_epochlevelacclist[-1])
        # final_state=model.state_dict()
        # model.eval()
        final_state=None
        return final_state

    def fusing_bn_two(self,model,agent,tasklist):
        # model_dict = deepcopy(model.state_dict())
        beta = self.beta
        ans = deepcopy(self.agent.modelist[0].state_dict())
        for k in ans.keys():
            # if k in ["running_mean" "running_var"]:
            if k.__contains__("running_mean") or k.__contains__("running_var"):
                ans[k] = self.agent.modelist[0].state_dict()[k] + (
                            self.agent.modelist[1].state_dict()[k] - self.agent.modelist[0].state_dict()[
                        k]) * beta  # Linear connector
        model.load_state_dict(ans)
        del ans
        # for n in model.state_dict().keys():
        #     if n.__contains__("running_var"):
        #         running_varname = n
        #         running_meanname = n.replace("running_var", "running_mean")
        #         varlist = []
        #         meanlist = []
        #
        #         for i in tasklist:
        #             var = agent.state_dictlist[i][running_varname]
        #             mean = agent.state_dictlist[i][running_meanname]
        #             if i==0:
        #                 varlist.append(var*(1-self.beta))
        #                 meanlist.append(mean*(1-self.beta))
        #             else:
        #                 varlist.append(var*self.beta)
        #                 meanlist.append(mean*self.beta)
        #             assert (i<=1)
        #
        #         if len(meanlist):
        #             meanarray = torch.stack(meanlist)
        #             vararray = torch.stack(varlist)
        #             mean_mean = torch.sum(meanarray, dim=0)
        #             mean_var = torch.sum(vararray, dim=0)
        #             model_dict[running_varname].copy_(mean_var)
        #             model_dict[running_meanname].copy_(mean_mean)
        #
        # model.load_state_dict(model_dict)
        ##################fusing bn

    # def meta_fusingGradigent_two(self, model, weightmodel, Grad_Dictlist, tasklist,Grad_Dict1,Grad_Dict2,ifdifupdating=True):
    #     '''metaupdating now'''
    #     from collections import OrderedDict
    #     metaGF_dict = OrderedDict()
    #     Conflict_LOSS = 0.0
    #     maxv=0.1
    #     for keys,p in model.named_parameters():
    #         weight_sum = 0
    #         if keys.__contains__("running_mean") or keys.__contains__( "running_var") or keys.__contains__("num_batches_tracked"):
    #             continue
    #         if p.dim()==4:
    #             for idx in tasklist:
    #                 auxliary=0
    #                 if  weightmodel.scalinglist[idx].gradlist.__contains__(keys):
    #                     tmpweight = abs(getattr(weightmodel.scalinglist[idx], keys.replace(".", "#")).w)
    #                     if tmpweight is not None:
    #                         # auxliary = torch.clamp(self.expand(tmpweight, p), max=maxv, min=-maxv)
    #                         auxliary = maxv*torch.tanh_(tmpweight)
    #                         # print(auxliary)
    #                         # exit(0)
    #
    #                 assert (idx<=1)
    #                 if idx==0:
    #                     w_expand=(1-self.beta)+auxliary*0
    #                 else:
    #                     w_expand = (self.beta)+auxliary*0
    #                 w_expand = (w_expand / (torch.sum(w_expand, dim=1, keepdim=True) + 1e-10).pow(1))
    #                 w_expand=self.expand(w_expand,p)
    #                 adjusted_p = w_expand * Grad_Dictlist[idx][keys]  # reallocating the imortance channel for each exit
    #                 if metaGF_dict.__contains__(keys):
    #                     metaGF_dict[keys] = metaGF_dict[keys] + adjusted_p
    #                     weight_sum = weight_sum + w_expand
    #                 else:
    #                     metaGF_dict[keys] = adjusted_p
    #                     weight_sum =w_expand
    #         else:
    #             for idx in tasklist:
    #                 auxliary=0
    #                 if  weightmodel.scalinglist[idx].gradlist.__contains__(keys):
    #                     tmpweight = abs(getattr(weightmodel.scalinglist[idx], keys.replace(".", "#")).w)
    #                     if tmpweight is not None:
    #                         # auxliary = torch.clamp(tmpweight, max=maxv, min=-maxv)
    #                         auxliary = (maxv * torch.tanh_(tmpweight))
    #                 assert (idx<=1)
    #
    #                 if idx==0:
    #                     w_expand=(1-self.beta)
    #                 else:
    #                     w_expand = (self.beta)
    #                 # if auxliary.dim()==2:
    #                     # print(w_expand.shape)
    #                     # w_expand = (w_expand / (torch.sum(w_expand, dim=1, keepdim=True) + 1e-10).pow(1))
    #                     # w_expand = self.expand(w_expand, p)
    #                 adjusted_p = w_expand * Grad_Dictlist[idx][keys]  # reallocating the imortance channel for each exit
    #                 if metaGF_dict.__contains__(keys):
    #                     metaGF_dict[keys] = metaGF_dict[keys] + adjusted_p
    #                     weight_sum = weight_sum + w_expand
    #                 else:
    #                     metaGF_dict[keys] = adjusted_p
    #                     weight_sum =w_expand
    #         '''calculating average'''
    #         if not metaGF_dict.__contains__(keys):
    #             metaGF_dict[keys]=0*p.data
    #         else:
    #             # metaGF_dict[name] = metaGF_dict[name]/(weight_sum+EPS)
    #             metaGF_dict[keys] =1.*metaGF_dict[keys] / (weight_sum + EPS)-p.data.detach()
    #         p.update = (metaGF_dict[keys])
    #
    #     if ifdifupdating:
    #         update_module(model)
    #         return metaGF_dict
    #     else:
    #         for name, p in model.named_parameters():
    #             if metaGF_dict.__contains__(name):
    #                 p.data =p.data+ ((metaGF_dict[name])).detach()
    #
    #         return Conflict_LOSS
    def meta_fusingGradigent_two(self, model, weightmodel, Grad_Dictlist, tasklist,Grad_Dict1,Grad_Dict2,ifdifupdating=True):
        from collections import OrderedDict
        metaGF_dict = OrderedDict()
        Conflict_LOSS = 0.0

        for keys, p in model.named_parameters():
            # print(keys)
            # for keys in model.state_dict():
            weight_sum = 0
            # p=model.state_dict()[keys]
            if keys.__contains__("running_mean") or keys.__contains__("running_var") or keys.__contains__(
                    "num_batches_tracked"):
                continue

            # rmnist:max 2
            # core :max 1 65  max 0.5 58  max2 63.9
            # maxv=0.5
            # max 2.0
            maxv = 2.0
            if p.dim() == 4:
                for idx in tasklist:
                    auxliary = 0
                    ratio1 = 1
                    ratio2 = 1
                    if weightmodel.weightlist[idx].gradlist.__contains__(keys):

                        tmpweight = abs(getattr(weightmodel.scalinglist[idx], keys.replace(".", "#")).w)
                        tmpweight_norm = getattr(weightmodel.weightlist[idx], keys.replace(".", "#")).w
                        if tmpweight is not None:
                            # tmpconnection = torch.abs(tmpweight)
                            # w_ = tmpconnection
                            # auxliary = self.expand(w_ / (torch.sum(w_, dim=1, keepdim=True) + 1e-10).pow(1), p)
                            max = maxv
                            auxliary = torch.clamp(self.expand(tmpweight, p), max=max, min=-max)

                            mean = torch.mean(tmpweight_norm, dim=1, keepdim=True)
                            ratio1 = ((1 - self.beta) / mean).expand_as(tmpweight_norm)
                            ratio2 = (self.beta / mean).expand_as(tmpweight_norm)

                    assert (idx <= 1)
                    if idx == 0:
                        w_expand = self.expand(ratio1 * tmpweight_norm, p)
                    else:
                        w_expand = self.expand(ratio2 * tmpweight_norm, p) + auxliary
                    adjusted_p = w_expand * Grad_Dictlist[idx][
                        keys]  # reallocating the imortance channel for each exit
                    if metaGF_dict.__contains__(keys):
                        metaGF_dict[keys] = metaGF_dict[keys] + adjusted_p
                        weight_sum = weight_sum + w_expand
                    else:
                        metaGF_dict[keys] = adjusted_p
                        weight_sum = w_expand

            elif p.dim() == 2:
                for idx in tasklist:
                    auxliary = 0
                    ratio1 = 1
                    ratio2 = 1
                    if weightmodel.weightlist[idx].gradlist.__contains__(keys):
                        tmpweight_norm = getattr(weightmodel.weightlist[idx], keys.replace(".", "#")).w
                        tmpweight = getattr(weightmodel.scalinglist[idx], keys.replace(".", "#")).w
                        if tmpweight is not None:
                            tmpweight = abs(tmpweight)
                            # tmpconnection = tmpweight_norm
                            # w_ = tmpconnection
                            # tmp = self.expand(w_ / (torch.sum(w_, dim=1, keepdim=True) + 1e-10).pow(1), p)
                            #
                            # max = maxv
                            # auxliary = torch.clamp(tmpweight, max=max, min=-max)
                            # mean = torch.mean(tmp, dim=1, keepdim=True)
                            # ratio1 = ((1 - self.beta) / mean).expand_as(tmpweight_norm)
                            # ratio2 = (self.beta / mean).expand_as(tmpweight_norm)
                            # assert (idx <= 1)
                            # if idx == 0:
                            #     w_expand = ratio1 * tmp
                            # else:
                            #     w_expand = ratio2 * tmp + auxliary

                            # max = maxv
                            # auxliary = torch.clamp(tmpweight,max=max,min=-max)
                            # mean = torch.mean(tmpweight_norm, dim=1,keepdim=True)
                            # ratio1 = ((1 - self.beta) / mean).expand_as(tmpweight_norm)
                            # ratio2 = (self.beta / mean).expand_as(tmpweight_norm)
                            # assert (idx<=1)
                            # if idx == 0:
                            #     w_expand = ratio1 * tmpweight_norm
                            # else:
                            #     w_expand = ratio2 * tmpweight_norm + auxliary

                            max = maxv
                            auxliary = torch.clamp(tmpweight, max=max, min=-max)
                            mean = torch.sum(tmpweight_norm, dim=1, keepdim=True)
                            ratio1 = ((1 - self.beta) / mean).expand_as(tmpweight_norm)
                            ratio2 = (self.beta / mean).expand_as(tmpweight_norm)
                            assert (idx <= 1)
                            if idx == 0:
                                w_expand = ratio1 * tmpweight_norm + auxliary
                            else:
                                w_expand = ratio2 * tmpweight_norm + auxliary

                            # mean = torch.mean(tmpweight_norm, dim=1, keepdim=True)
                            # ratio1 = (1 - self.beta)
                            # ratio2 = self.beta
                            # assert (idx <= 1)
                            # if idx == 0:
                            #     w_expand = ratio1
                            # else:
                            #     w_expand = ratio2  + auxliary

                            # print("=======")
                            # print(tmpweight.shape)
                            # print(auxliary)
                            # print(w_expand.shape)
                            # print(Grad_Dictlist[idx][keys].shape)
                            # print("=======")
                            adjusted_p = w_expand * Grad_Dictlist[idx][
                                keys]  # reallocating the imortance channel for each exit
                            if metaGF_dict.__contains__(keys):
                                metaGF_dict[keys] = metaGF_dict[keys] + adjusted_p
                                weight_sum = weight_sum + w_expand
                            else:
                                metaGF_dict[keys] = adjusted_p
                                weight_sum = w_expand
                    else:
                        ratio1 = (1 - self.beta)
                        ratio2 = self.beta
                        assert (idx <= 1)
                        if idx == 0:
                            w_expand = ratio1
                        else:
                            w_expand = ratio2
                        # print("=======")
                        # print(tmpweight.shape)
                        # print(auxliary)
                        # print(w_expand.shape)
                        # print(Grad_Dictlist[idx][keys].shape)
                        # print("=======")
                        adjusted_p = w_expand * Grad_Dictlist[idx][
                            keys]  # reallocating the imortance channel for each exit
                        if metaGF_dict.__contains__(keys):
                            metaGF_dict[keys] = metaGF_dict[keys] + adjusted_p
                            weight_sum = weight_sum + w_expand
                        else:
                            metaGF_dict[keys] = adjusted_p
                            weight_sum = w_expand

            # if p.dim()==4:
            #     for idx in tasklist:
            #         auxliary=0
            #         ratio1=1
            #         ratio2=1
            #         if  weightmodel.weightlist[idx].gradlist.__contains__(keys):
            #
            #             tmpweight = abs(getattr(weightmodel.scalinglist[idx], keys.replace(".", "#")).w)
            #             tmpweight_norm = getattr(weightmodel.weightlist[idx], keys.replace(".", "#")).w
            #             if tmpweight is not None:
            #                 auxliary = torch.clamp(self.expand(tmpweight, p),max=0.4,min=-0.4)
            #                 mean=torch.mean(tmpweight_norm,dim=1)
            #         assert (idx<=1)
            #         if idx==0:
            #             w_expand=(1 - self.beta)
            #         else:
            #             w_expand =self.beta+auxliary
            #
            #         adjusted_p = w_expand * Grad_Dictlist[idx][
            #             keys]  # reallocating the imortance channel for each exit
            #         if metaGF_dict.__contains__(keys):
            #             metaGF_dict[keys] = metaGF_dict[keys] + adjusted_p
            #             weight_sum = weight_sum + w_expand
            #         else:
            #             metaGF_dict[keys] = adjusted_p
            #             weight_sum =w_expand
            #
            # elif p.dim()==2:
            #     for idx in tasklist:
            #         auxliary=0
            #         ratio1 = 1
            #         ratio2 = 1
            #         if  weightmodel.weightlist[idx].gradlist.__contains__(keys):
            #             tmpweight_norm = getattr(weightmodel.weightlist[idx], keys.replace(".", "#")).w
            #             tmpweight = abs(getattr(weightmodel.scalinglist[idx], keys.replace(".", "#")).w)
            #             if tmpweight is not None:
            #                 auxliary = torch.clamp(tmpweight,max=0.4,min=-0.4)
            #                 mean = torch.mean(tmpweight_norm, dim=1,keepdim=True)
            #         assert (idx<=1)
            #         if idx == 0:
            #             w_expand = (1 - self.beta)
            #         else:
            #             w_expand = self.beta + auxliary
            #         adjusted_p = w_expand * Grad_Dictlist[idx][
            #             keys]  # reallocating the imortance channel for each exit
            #         if metaGF_dict.__contains__(keys):
            #             metaGF_dict[keys] = metaGF_dict[keys] + adjusted_p
            #             weight_sum = weight_sum + w_expand
            #         else:
            #             metaGF_dict[keys] = adjusted_p
            #             weight_sum =w_expand
            else:
                for idx in tasklist:
                    # if not weightmodel.weightlist[idx].gradlist.__contains__(name):
                    #     continue

                    assert (idx <= 1)
                    if idx == 0:
                        w_expand = (1 - self.beta)
                    else:
                        w_expand = (self.beta)
                    adjusted_p = w_expand * Grad_Dictlist[idx][keys]  # reallocating the imortance channel for each exit
                    if metaGF_dict.__contains__(keys):
                        metaGF_dict[keys] = metaGF_dict[keys] + adjusted_p
                        weight_sum = weight_sum + w_expand
                    else:
                        metaGF_dict[keys] = adjusted_p
                        weight_sum = w_expand

            '''calculating average'''
            if not metaGF_dict.__contains__(keys):
                metaGF_dict[keys] = 0 * p.data
            else:
                # metaGF_dict[name] = metaGF_dict[name]/(weight_sum+EPS)
                metaGF_dict[keys] = 1. * metaGF_dict[keys] / (weight_sum + EPS) - p.data.detach()
            p.update = (metaGF_dict[keys])

        if ifdifupdating:
            update_module(model)
            return metaGF_dict
        else:
            for name, p in model.named_parameters():
                if metaGF_dict.__contains__(name):
                    p.data = p.data + ((metaGF_dict[name])).detach()

            return Conflict_LOSS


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
            # if not weightmodel.weightlist[idx].gradlist.__contains__(n):
            #     # Grad_Dict[n] = torch.zeros_like(p).to(p.device)
            #     continue
            Grad_Dict[n] =((model.state_dict())[n]).detach() #-g
            Grad_Dict[n].requires_grad=False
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
                adjusted_p =(tmpGrad_Dictlist[idx][name])
                tmp_list.append(adjusted_p.flatten())
            glist.append(torch.cat(tmp_list))
        '''NxMxD ,N is the number of task and M means the number of the shared channel,D means the dimension of the gradients'''
        shared_matrix = torch.stack(glist)
        # normalize_direction = shared_matrix / (gradient_norm + self.eps)
        '''calculating the conflict map----cosine-similarity*scale_ratio'''
        conflictmap = shared_matrix @ shared_matrix.transpose(-2, -1)
        normfactor=torch.diag(conflictmap)+self.eps

        conflictmap = -conflictmap/normfactor
        # print(conflictmap)

        conflictloss = torch.nn.functional.relu(conflictmap+0.2).mean()
        # if conflictloss>0:
        #     print(">>>>>>>conflict happen>>>>>>>>>>>>>>>>\n\n")
        return conflictloss
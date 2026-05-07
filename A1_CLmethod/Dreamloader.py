import torch
import torch.nn as nn
# from sympy.physics.units import percent
from torch.utils.data import DataLoader
from torch.utils.data import Dataset
import numpy as np
# from transformers.utils.fx import torch_nn_mseloss


class DreamDatasets_mixed(Dataset):
    def __init__(self,memory_staticlist):
        super(DreamDatasets_mixed,self).__init__()
        self.tasknum=len(memory_staticlist)
        self.dreamdata_tensorlist=[]
        self.dreamdata_tasklist=[]
        self.dreamdata_labellist=[]
        for taskid in range(0,self.tasknum):
            # memory_static = {"dreaminput": best_inputs.cpu(), "label": targets}
            if memory_staticlist[taskid] is None:
                continue
            tmpdream=memory_staticlist[taskid]['dreaminput']
            if not (memory_staticlist[taskid].__contains__("logits")):
                tmplabel=memory_staticlist[taskid]['label']
            else:
                tmplabel=memory_staticlist[taskid]['logits']
            tmptask=torch.tensor([taskid]*tmplabel.shape[0])

            self.dreamdata_tasklist.append(tmptask)
            self.dreamdata_tensorlist.append(tmpdream)
            self.dreamdata_labellist.append(tmplabel)

        self.dreamdata_label=torch.cat(self.dreamdata_labellist,dim=0)
        self.dreamdata_task= torch.cat(self.dreamdata_tasklist,dim=0).cuda()
        self.dreamdata_tensor = torch.cat(self.dreamdata_tensorlist,dim=0)

    def __len__(self):
        return self.dreamdata_tensor.shape[0]

    def __getitem__(self, idx):
        inputdata=self.dreamdata_tensor[idx,:,:,:]
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])

        label=self.dreamdata_label[idx]
        taskid=self.dreamdata_task[idx]

        return inputdata,label,taskid


class DreamDatasets_(Dataset):
    def __init__(self,memory_staticlist,batchsize=32):
        super(DreamDatasets_,self).__init__()
        self.tasknum=len(memory_staticlist)
        self.dreamdata_tensorlist=[]
        self.dreamdata_tasklist=[]
        self.dreamdata_labellist=[]
        for taskid in range(0,self.tasknum):
            # memory_static = {"dreaminput": best_inputs.cpu(), "label": targets}
            if memory_staticlist[taskid] is None:
                continue
            tmpdream=memory_staticlist[taskid]['dreaminput']
            tmplabel=memory_staticlist[taskid]['feature']
            tmptask=torch.tensor([taskid]*tmplabel.shape[0])
            # print(tmplabel.shape[0],batchsize)
            assert tmplabel.shape[0]==batchsize
            self.dreamdata_tasklist.append(tmptask.cuda())
            self.dreamdata_tensorlist.append(tmpdream)
            self.dreamdata_labellist.append(tmplabel)

        # self.dreamdata_label=torch.cat(self.dreamdata_labellist,dim=0)
        # self.dreamdata_task= torch.cat(self.dreamdata_tasklist,dim=0).cuda()
        # self.dreamdata_tensor = torch.cat(self.dreamdata_tensorlist,dim=0)
        self.batchsize=batchsize

    def __len__(self):
        return len(self.dreamdata_tasklist)

    def __getitem__(self, idx):
        # print(idx,self.dreamdata_tensor.shape,self.batchsize)
        inputdata=self.dreamdata_tensorlist[idx]
        label=self.dreamdata_labellist[idx]
        taskid=self.dreamdata_tasklist[idx]

        return inputdata,label,taskid


class DreamDatasets(Dataset):
    def __init__(self,memory_staticlist,batchsize=32):
        super(DreamDatasets,self).__init__()
        self.tasknum=len(memory_staticlist)
        self.dreamdata_tensorlist=[]
        self.dreamdata_tasklist=[]
        self.dreamdata_labellist=[]
        for taskid in range(0,self.tasknum):
            # memory_static = {"dreaminput": best_inputs.cpu(), "label": targets}
            if memory_staticlist[taskid] is None:
                continue
            tmpdream=memory_staticlist[taskid]['dreaminput']
            if not (memory_staticlist[taskid].__contains__("logits")):
                tmplabel=memory_staticlist[taskid]['label']
            else:
                tmplabel=memory_staticlist[taskid]['logits']
            tmptask=torch.tensor([taskid]*tmplabel.shape[0])
            # assert tmplabel.shape[0]==batchsize
            self.dreamdata_tasklist.append(tmptask.cuda())
            self.dreamdata_tensorlist.append(tmpdream)
            self.dreamdata_labellist.append(tmplabel)

        # self.dreamdata_label=torch.cat(self.dreamdata_labellist,dim=0)
        # self.dreamdata_task= torch.cat(self.dreamdata_tasklist,dim=0).cuda()
        # self.dreamdata_tensor = torch.cat(self.dreamdata_tensorlist,dim=0)
        self.batchsize=batchsize

    def __len__(self):
        return len(self.dreamdata_tasklist)

    def __getitem__(self, idx):
        # print(idx,self.dreamdata_tensor.shape,self.batchsize)
        inputdata=self.dreamdata_tensorlist[idx]
        label=self.dreamdata_labellist[idx]
        taskid=self.dreamdata_tasklist[idx]

        return inputdata,label,taskid

class FullsizeRawDatasets(Dataset):
    def __init__(self, train_dataset_splits):
        self.dreamdata_tensorlist = []
        self.dreamdata_tasklist = []
        self.dreamdata_labellist = []
        for taskid in range(0,len(train_dataset_splits.keys())):
            tmptaskdata=train_dataset_splits[str(taskid+1)]
            for i, (inputs, target, task) in enumerate(tmptaskdata):
                self.dreamdata_tensorlist.append(inputs)
                self.dreamdata_labellist.append(torch.tensor(target,dtype=torch.long))
                tmptask = torch.tensor(taskid)
                self.dreamdata_tasklist.append(tmptask)

        self.dreamdata_label = torch.stack(self.dreamdata_labellist, dim=0).unsqueeze(1)
        self.dreamdata_task = torch.stack(self.dreamdata_tasklist, dim=0).cuda()
        self.dreamdata_tensor = torch.stack(self.dreamdata_tensorlist, dim=0)


    def __len__(self):
        return self.dreamdata_tensor.shape[0]

    def __getitem__(self, idx):
        inputdata = self.dreamdata_tensor[idx, :, :, :]
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])

        # for c in range(3):
        #     m, s = mean[c], std[c]
        #     inputdata[c,:,:] = (inputdata[c,:,:]- m)/s

        label = self.dreamdata_label[idx]
        taskid = self.dreamdata_task[idx]

        return inputdata, label, taskid



class FullsizeRawDatasets_predefinedid(Dataset):
    def __init__(self, train_dataset_splits,tasklist,dreamsize,task_names,args):
        self.dreamdata_tensorlist = []
        self.dreamdata_tasklist = []
        self.dreamdata_labellist = []

        for taskid in range(0,len(train_dataset_splits.keys())):
            if taskid not in tasklist:
                continue
            val_name = task_names[taskid]
            train_data = train_dataset_splits[val_name]
            train_loader = torch.utils.data.DataLoader(train_data,
                                                       batch_size=1, shuffle=False,
                                                       num_workers=args.workers)

            realimg_list = []
            targetslist = []
            targets = torch.LongTensor([taskid for _ in range(dreamsize)]).to('cuda')

            total_num = 0
            classnum = 10
            sample_perclass = targets.shape[0] // classnum
            for c in range(0, classnum):
                if c == (classnum - 1):
                    targets[c * sample_perclass:] = torch.LongTensor([c]).to('cuda')
                    targetslist.append(targets[c * sample_perclass:])
                else:

                    targets[c * sample_perclass:(c + 1) * sample_perclass] = torch.LongTensor([c]).to('cuda')
                    targetslist.append(targets[c * sample_perclass:(c + 1) * sample_perclass])
            for iii in range(0,targets.shape[0]):
                # self.dreamdata_tasklist.append(torch.tensor(taskid))
                self.dreamdata_labellist.append(targets[iii])
            for c in range(0, classnum):
                realimg_list.append([])

            for i, (inputs_, target, task) in enumerate(train_loader):
                for c in range(0, classnum):
                    if target == c:
                        # realimg_list[c].append(inputs_[mask, :, :, :].cpu())
                        if len(realimg_list[c]):
                            if not (torch.stack(realimg_list[c], dim=0)).shape[0] >= sample_perclass:
                                realimg_list[c].append(inputs_.cpu())
                                total_num += 1
                        else:
                            realimg_list[c].append(inputs_.cpu())
                            total_num += 1

                    if total_num >= dreamsize:
                        tmprealimg_list = []
                        for c in range(0, classnum):
                            tmprealimg_list.append([])

                        for c in range(0, classnum):
                            tmprealimg_list[c] = torch.stack(realimg_list[c], dim=0)

                        batch_img = torch.cat(tmprealimg_list, dim=0)

                        for iii in range(0,batch_img.shape[0]):
                            self.dreamdata_tasklist.append(torch.tensor(taskid))
                            self.dreamdata_tensorlist.append(batch_img[iii,:,:,:])
                        break

                if total_num >= dreamsize:
                    break

        self.dreamdata_label = torch.stack(self.dreamdata_labellist, dim=0).unsqueeze(1)
        self.dreamdata_task = torch.stack(self.dreamdata_tasklist, dim=0).cuda()
        self.dreamdata_tensor = torch.stack(self.dreamdata_tensorlist, dim=0).squeeze(1)


    def __len__(self):
        return self.dreamdata_tensor.shape[0]

    def __getitem__(self, idx):
        inputdata = self.dreamdata_tensor[idx, :, :, :]
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])

        # for c in range(3):
        #     m, s = mean[c], std[c]
        #     inputdata[c,:,:] = (inputdata[c,:,:]- m)/s

        label = self.dreamdata_label[idx]
        taskid = self.dreamdata_task[idx]

        return inputdata, label, taskid


def my_collate(batch):
    r"""Puts each data field into a tensor with outer dimension batch size"""
    return torch.cat([d[0] for d in batch],dim=0), torch.cat([d[1] for d in batch],dim=0), torch.cat([d[2] for d in batch],dim=0)
    # return torch.stack([d[0] for d in batch]),torch.stack([d[1] for d in batch]),torch.stack([d[2] for d in batch])


def my_collate2(batch):
    r"""Puts each data field into a tensor with outer dimension batch size"""
    # return torch.cat([d[0] for d in batch],dim=0), torch.cat([d[1] for d in batch],dim=0), torch.cat([d[2] for d in batch],dim=0)
    return torch.stack([d[0] for d in batch]),torch.stack([d[1] for d in batch]),torch.stack([d[2] for d in batch])
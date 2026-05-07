import os
import sys
import argparse
import torch
import numpy as np
from random import shuffle
from collections import OrderedDict
from dataloaders.datasetGen import SplitGen, PermutedGen
from utils.utils import factory
import random
from torch.autograd import Variable
import copy
import time
from common_args import get_args


def run(args):
    print("-----------Fusion policy ablation study TPNSP+NSP--------------")
    args.save = "./Ablation_TPNSP_fusionbarrier/"
    assert os.path.exists(args.save)
    # Prepare dataloaders
    # train_dataset, val_dataset = dataloaders.base.__dict__[args.dataset](args.dataroot, args.train_aug)
    train_dataset, val_dataset = factory(
        'dataloaders', 'base', args.dataset)(args.dataroot, args.train_aug)
    if args.n_permutation > 0:
        train_dataset_splits, val_dataset_splits, task_output_space = PermutedGen(train_dataset, val_dataset,
                                                                                  args.n_permutation,
                                                                                  remap_class=not args.no_class_remap)
    else:
        train_dataset_splits, val_dataset_splits, task_output_space = SplitGen(train_dataset, val_dataset,
                                                                               first_split_sz=args.first_split_size,
                                                                               other_split_sz=args.other_split_size,
                                                                               rand_split=args.rand_split,
                                                                               remap_class=not args.no_class_remap)

    # Prepare the Agent (model)
    dataset_name = args.dataset + \
                   '_{}'.format(args.first_split_size) + \
                   '_{}'.format(args.other_split_size)
    agent_config = {'model_lr': args.model_lr, 'momentum': args.momentum, 'model_weight_decay': args.model_weight_decay,
                    'schedule': args.schedule,
                    'model_type': args.model_type, 'model_name': args.model_name, 'model_weights': args.model_weights,
                    'out_dim': {'All': args.force_out_dim} if args.force_out_dim > 0 else task_output_space,
                    'model_optimizer': args.model_optimizer,
                    'print_freq': args.print_freq,
                    'gpu': True if args.gpuid[0] >= 0 else False,
                    'with_head': args.with_head,
                    'reset_model_opt': args.reset_model_opt,
                    'reg_coef': args.reg_coef,
                    'head_lr': args.head_lr,
                    'svd_lr': args.svd_lr,
                    'bn_lr': args.bn_lr,
                    'svd_thres': args.svd_thres,
                    'gamma': args.gamma,
                    'dataset_name': dataset_name
                    }

    # agent = agents.__dict__[args.agent_type].__dict__[args.agent_name](agent_config)
    agent = factory('svd_agent', args.agent_type, args.agent_name)(agent_config)

    # Decide split ordering
    task_names = sorted(list(task_output_space.keys()), key=int)
    print('Task order:', task_names)

    acc_table = OrderedDict()
    acc_table_train = OrderedDict()
    for i in range(len(task_names)):

        if i>2:
            break
        train_name = task_names[i]
        print('======================', train_name,
              '=======================')
        train_loader = torch.utils.data.DataLoader(train_dataset_splits[train_name],
                                                   batch_size=args.batch_size, shuffle=True,
                                                   num_workers=args.workers)
        val_loader = torch.utils.data.DataLoader(val_dataset_splits[train_name],
                                                 batch_size=args.batch_size, shuffle=False,
                                                 num_workers=args.workers)

        if args.incremental_class:
            agent.add_valid_output_dim(task_output_space[train_name])

        if i > 0:
            agent.pre_model = copy.deepcopy(agent.model).cuda()
            agent.model_optimizer.switch = True
            agent.train_task(train_loader, val_loader)
            torch.save(agent.model.state_dict(), args.save + "NSP_{}_slowmodel.pth".format(i))

            # agent.model.load_state_dict(o_model)
            print('Classifier Optimizer is reset!')
            agent.init_model_optimizer()
            agent.model_optimizer.switch = False
            agent.train_task(train_loader, val_loader)
            torch.save(agent.model.state_dict(), args.save + "NSP_{}_fastmodel.pth".format(i))
        else:
            agent.model.load_state_dict(torch.load(args.save + "task_{}_model.pth".format(i)))
            agent.train_task(train_loader, val_loader)
            print("----making sure the initialized model the same------")
            agent.model.load_state_dict(torch.load(args.save + "task_{}_model.pth".format(i)))

        agent.after_train(train_loader)
        torch.cuda.empty_cache()

        # Evaluate
    return acc_table, task_names


if __name__ == '__main__':
    args = get_args(sys.argv[1:])
    args.model_optimizer = "Adam"
    args.agent_type = "svd_based"
    args.agent_name = "svd_based"
    args.model_name = "resnet18"
    args.model_type = "resnet"
    args.comparison_baseline = "./outputs_svd/rehearsal/cifar100-10/purenullspace_epoch5_.log"

    avg_final_acc = np.zeros(args.repeat)
    final_bwt = np.zeros(args.repeat)
    torch.cuda.set_device(args.gpuid[0])
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpuid[0])
    # Seed
    SEED = 0
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    random.seed(SEED)
    torch.cuda.manual_seed(SEED)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    if torch.cuda.is_available():
        torch.cuda.manual_seed(SEED)

    for r in range(args.repeat):

        # Run the experiment
        acc_table, task_names = run(args)
        print(acc_table)

        # Calculate average performance across tasks
        # Customize this part for a different performance metric
        avg_acc_history = [0] * len(task_names)
        bwt_history = [0] * len(task_names)
        for i in range(len(task_names)):
            train_name = task_names[i]
            cls_acc_sum = 0
            backward_transfer = 0
            for j in range(i + 1):
                val_name = task_names[j]
                cls_acc_sum += acc_table[val_name][train_name]
                backward_transfer += acc_table[val_name][train_name] - \
                                     acc_table[val_name][val_name]
            avg_acc_history[i] = cls_acc_sum / (i + 1)
            bwt_history[i] = backward_transfer / i if i > 0 else 0
            print('Task', train_name, 'average acc:', avg_acc_history[i])
            print('Task', train_name, 'backward transfer:', bwt_history[i])

        # Gather the final avg accuracy
        avg_final_acc[r] = avg_acc_history[-1]
        final_bwt[r] = bwt_history[-1]

        # Print the summary so far
        print('===Summary of experiment repeats:',
              r + 1, '/', args.repeat, '===')
        print('The last avg acc of all repeats:', avg_final_acc)
        print('The last bwt of all repeats:', final_bwt)
        print('acc mean:', avg_final_acc.mean(),
              'acc std:', avg_final_acc.std())
        print('bwt mean:', final_bwt.mean(), 'bwt std:', final_bwt.std())

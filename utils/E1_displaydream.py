import os
import sys
from dataloaders.datasetGen import SplitGen, PermutedGen
from A1_CLmethod.svd_agent_BiDir.svd_based import SVDAgentAvg
from utils.utils import factory
from common_args import get_args
from A1_CLmethod.DRMGF import *
from Gradient_tools.DeepDream_higherOrderV2 import *

color=['red','#FF9800','#757575','#FFEB3B','#448AFF','#009688', '#8BC34A','#DCEDC8','#9ACD32','#F5DEB3','#40E0D0','#008080','#4682B4','#6A5ACD','#C0C0C0','#2E8B57'
       ,'#BC8F8F','#FFC0CB','#DA70D6','#FDF5E6','#87CEFA','blue','yellow','black','gray']



def obtaining_taskdream(taskid, taskmodel, agent, tasknamelist,dataset_source):
    '''

    Args:
        taskid: 0-9

    Returns:

    '''
    print("-----------obtaining the knowledge of task-specific routes-----------")
    if not os.path.exists(args.dreampath + "task{}_dream.pth".format(taskid + 1)):
        # obtaining the knowledge of task-specific routes
        # feature,logits

        train_dataset, val_dataset = factory(
            'dataloaders', 'base', args.dataset)(args.dataroot, args.train_aug)
        train_dataset_splits, val_dataset_splits, task_output_space = SplitGen(train_dataset, val_dataset,
                                                                               first_split_sz=args.first_split_size,
                                                                               other_split_sz=args.other_split_size,
                                                                               rand_split=args.rand_split,
                                                                               remap_class=not args.no_class_remap)
        train_name = tasknamelist[taskid]

        train_loader = torch.utils.data.DataLoader(train_dataset_splits[train_name],
                                                   batch_size=args.batch_size, shuffle=True,
                                                   num_workers=args.workers)

        agent.dream_generator.net_teacher.load_state_dict(taskmodel.state_dict())
        agent.dream_generator.dataloader = train_loader

        if dataset_source=="TinyImageNet":
            targets = torch.LongTensor([random.randint(0, 7) for _ in range(args.dreamsize)]).to('cuda')
            agent.dream_generator.classnum=8
        else:
            targets = torch.LongTensor([random.randint(0, 9) for _ in range(args.dreamsize)]).to('cuda')
            agent.dream_generator.classnum=10

        best_inputs, best_targets = agent.dream_generator.generate_batch(str(taskid + 1), targets, args.save)

        memory_static = {"dreaminput": best_inputs.cpu(), "label": best_targets}
        torch.save(memory_static, args.dreampath + "task{}_dream.pth".format(taskid + 1))
        print(">>>>>>>saving the dream of task {}".format(taskid + 1))

    else:
        memory_static = torch.load(args.dreampath + "task{}_dream.pth".format(taskid + 1))
    agent.tasknames = tasknamelist
    agent.memory_stacklist.append(memory_static)
    print("-----------finishing obtaining the knowledge of task-specific routes-----------")


def run(args,modelpath):
    if not os.path.exists('outputs'):
        os.mkdir('outputs')
    if not os.path.exists(args.save):
        os.makedirs(args.save)
    t = time.localtime()

    args.save = args.save + "/" + "E0Obtaining_dream" + str(
        t.tm_year) + '-' + str(t.tm_mon) + '-' + str(
        t.tm_mday) + '-' + str(t.tm_hour) + '-' + str(t.tm_min) + '-' + str(t.tm_sec) + "/"

    if not os.path.exists(args.save):
        os.makedirs(args.save)
    args.dreampath = args.save + "/dream/"

    if not os.path.exists(args.dreampath):
        os.makedirs(args.dreampath)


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
    args.dreamsize = 20
    args.dreambatchsize = 100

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
                    'dataset_name': dataset_name,
                    'dreambatchsize': args.dreambatchsize,

                    'r_feature': args.r_feature,
                    'first_bn_multiplier': args.first_bn_multiplier,
                    'tv_l1': args.tv_l1,
                    'tv_l2': args.tv_l2,
                    'l2': args.l2,
                    'lr': args.lr,
                    'main_loss_multiplier': args.main_loss_multiplier,
                    'dreamsize': args.dreamsize,

                    'dataset_source':args.dataset,
                    }

    agent = SVDAgentAvg(agent_config)

    # Decide split ordering
    task_names = sorted(list(task_output_space.keys()), key=int)
    print('Task order:', task_names)

    tasknamelist = []
    for i in range(len(task_names)):
        agent.current_taskid = i
        train_name = task_names[i]
        tasknamelist.append(train_name)
        agent.tasknames = tasknamelist
        print('======================', train_name,
              '=======================')
        tmpmodel=torch.load(modelpath + "task_{}_model.pth".format(i),map_location="cuda:0")
        agent.model.load_state_dict(tmpmodel)
        obtaining_taskdream(i, agent.model, agent, tasknamelist,args.dataset)

if __name__ == '__main__':
    args = get_args(sys.argv[1:])
    avg_final_acc = np.zeros(args.repeat)
    final_bwt = np.zeros(args.repeat)
    torch.cuda.set_device(args.gpuid[0])
    # Seed
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpuid[0])
    args.model_optimizer = "Adam_bidir"
    args.agent_type = "svd_based"
    args.agent_name = "svd_based"
    args.model_name = "resnet18"
    args.model_type = "resnet"
    args.comparison_baseline = "./outputs_svd/rehearsal/cifar100-10/baselinebidir_behind15_connector_newnullspace.log"
    SEED = 0
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    random.seed(SEED)
    torch.cuda.manual_seed(SEED)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    if torch.cuda.is_available():
        torch.cuda.manual_seed(SEED)

    run(args,"/home/sunyi/A7_ContinualLearning/A0_BaseCL/obtained_model/BidirConnector_2023-10-23-4-17-24/")

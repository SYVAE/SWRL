import os
import sys
from collections import OrderedDict
from dataloaders.datasetGen import SplitGen, PermutedGen
from A1_CLmethod.svd_agent_BiDir.svd_based import SVDAgentAvg
from utils.utils import factory
from common_args import get_args
from showlog import showlog
from A1_CLmethod.DRMGF import *
from A1_CLmethod.Fusing_routes_v3_META import fusing_by_deepdream_twomodel_online
from Gradient_tools.DeepDream_higherOrderV2 import *

color=['red','#FF9800','#757575','#FFEB3B','#448AFF','#009688', '#8BC34A','#DCEDC8','#9ACD32','#F5DEB3','#40E0D0','#008080','#4682B4','#6A5ACD','#C0C0C0','#2E8B57'
       ,'#BC8F8F','#FFC0CB','#DA70D6','#FDF5E6','#87CEFA','blue','yellow','black','gray']



def obtaining_taskdream(taskid, taskmodel, agent, tasknamelist):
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

        targets = torch.LongTensor([random.randint(0, 9) for _ in range(args.dreamsize)]).to('cuda')
        # targets = torch.LongTensor([random.randint(0, 7) for _ in range(args.dreamsize)]).to('cuda')
        best_inputs, best_targets = agent.dream_generator.generate_batch(str(taskid + 1), targets, args.save)

        memory_static = {"dreaminput": best_inputs.cpu(), "label": best_targets}
        torch.save(memory_static, args.dreampath + "task{}_dream.pth".format(taskid + 1))
        print(">>>>>>>saving the dream of task {}".format(taskid + 1))

    else:
        memory_static = torch.load(args.dreampath + "task{}_dream.pth".format(taskid + 1))
    agent.tasknames = tasknamelist
    agent.memory_stacklist.append(memory_static)
    print("-----------finishing obtaining the knowledge of task-specific routes-----------")


def run(args):
    if not os.path.exists('outputs'):
        os.mkdir('outputs')
    if not os.path.exists(args.save):
        os.makedirs(args.save)
    t = time.localtime()

    args.save = args.save + "/" + "BidirConnector_" + str(
        t.tm_year) + '-' + str(t.tm_mon) + '-' + str(
        t.tm_mday) + '-' + str(t.tm_hour) + '-' + str(t.tm_min) + '-' + str(t.tm_sec) + "/"

    if not os.path.exists(args.save):
        os.makedirs(args.save)
    args.dreampath = args.save + "/dream/"

    if not os.path.exists(args.dreampath):
        os.makedirs(args.dreampath)

    tasktrainacclist1, taskvalacclist1, recordavg_trainacclist1, recordavg_valacclist1 = showlog(
        args.comparison_baseline)
    # recordavg_trainacclist1: list[taskid:list[trainacc]]
    recordavg_valacclist2 = []
    # plt.style.use(['./SciencePlots/scienceplots/styles/science.mplstyle',
    #                './SciencePlots/scienceplots/styles/journals/ieee.mplstyle'])

    fig, ax = plt.subplots()
    start_xaxis = 0
    for task in range(0, len(recordavg_valacclist1)):
        try:
            # ax.plot(range(start_xaxis,start_xaxis+len(tasktrainacclist[task])), np.stack(tasktrainacclist[task]),linestyle='-', color=color[task], label="task"+str(task))
            ax.plot(range(start_xaxis, start_xaxis + len(recordavg_valacclist1[task])),
                    np.stack(recordavg_valacclist1[task]),
                    linestyle='-', linewidth=1, color=color[task], label="task" + str(task))

            if task == len(recordavg_valacclist1) - 1:
                ax.plot(range(start_xaxis, start_xaxis + len(recordavg_valacclist1[task])),
                        np.stack(recordavg_valacclist1[task]),
                        linestyle='--', linewidth=1, marker='+', color=color[task], label="task" + str(task))
            start_xaxis += 1
        except:
            print("-")

    ax.grid(True, linestyle='--', alpha=0.4)
    # ax.legend(loc='lower right')
    ax.set_title("continual valacc")
    ax.set_xlabel('epoch)')
    ax.set_ylabel('Acc$(\%)$')
    # plt.show()
    plt.pause(0.01)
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
                    'dreamsize': args.dreamsize
                    }

    # agent = agents.__dict__[args.agent_type].__dict__[args.agent_name](agent_config)
    # agent = factory('svd_agent', args.agent_type,
    #                 args.agent_name)(agent_config)
    agent = SVDAgentAvg(agent_config)

    # Decide split ordering
    task_names = sorted(list(task_output_space.keys()), key=int)
    print('Task order:', task_names)

    acc_table = OrderedDict()
    acc_table_train = OrderedDict()

    '''--route--Grad_dict--model--'''
    for i in range(0, 2):
        agent.weightmodellist.append([])
        # agent.Grad_dict.append([])
        agent.state_dictlist.append([])
        agent.modelist.append(deepcopy(agent.model))  ###allocating memory for fusing
    agent.Optimizerlist.append([])

    print("--------------------------defining the first(history) task routes-----------------------")
    agent.weightmodellist[0] = None  # the fusing routes of previous tasks
    # agent.Grad_dict[0] = None
    agent.pre_model = None
    agent.state_dictlist[0] = None  # the 1D and statistics params of previous tasks

    print("--------------------------defining the second task routes-----------------------")
    weight_model2 = Meta_fusion_weights_list(agent.model, tasknum=1,
                                             SCALINGvalue=args.SCALINGvalue).cuda()  # online task inference routes
    agent.weightmodellist[1] = weight_model2.cuda()
    # agent.Grad_dict[1] = None
    agent.state_dictlist[1] = None  # the 1D and statistics params of online tasks

    tasknamelist = []
    for i in range(len(task_names)):
        if i>2:
            break
        agent.current_taskid = i
        train_name = task_names[i]
        tasknamelist.append(train_name)
        agent.tasknames = tasknamelist
        recordavg_valacclist2.append([])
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
            o_model = copy.deepcopy(agent.model.state_dict())
            agent.pre_model = copy.deepcopy(agent.model).cuda()

            agent.model_optimizer.switch = True
            agent.train_task(train_loader, val_loader)
            p_model = copy.deepcopy(agent.model.state_dict())  # Remember knowledge of previous tasks

            torch.save(p_model, args.save + "task_{}_pmodel.pth".format(i))
            if agent.state_dictlist[0] is None:
                agent.state_dictlist[0] = deepcopy(agent.model.state_dict())
            else:
                for k in agent.state_dictlist[0].keys():
                    agent.state_dictlist[0][k].copy_(agent.model.state_dict()[k])

            weight_model = Meta_fusion_weights_list(agent.model, tasknum=1, SCALINGvalue=args.SCALINGvalue).cuda()
            if agent.weightmodellist[0] is None:
                agent.weightmodellist[0] = deepcopy(weight_model)
            else:
                agent.weightmodellist[0].load_state_dict(weight_model.state_dict())

            ### agent.model.load_state_dict(o_model)
            print('Classifier Optimizer is reset!')
            agent.init_model_optimizer()
            agent.model_optimizer.switch = False
            agent.train_task(train_loader, val_loader)
            q_model = agent.model.state_dict()  # Learn new knowledge of current task

            torch.save(q_model, args.save + "task_{}_qmodel.pth".format(i))

            if agent.state_dictlist[1] is None:
                agent.state_dictlist[1] = deepcopy(agent.model.state_dict())
            else:
                for k in agent.state_dictlist[1].keys():
                    agent.state_dictlist[1][k].copy_(agent.model.state_dict()[k])
            weight_model = Meta_fusion_weights_list(agent.model, tasknum=1, SCALINGvalue=args.SCALINGvalue).cuda()
            if agent.weightmodellist[1] is None:
                agent.weightmodellist[1] = deepcopy(weight_model)
            else:
                agent.weightmodellist[1].load_state_dict(weight_model.state_dict())

            obtaining_taskdream(i, agent.model, agent, tasknamelist)

            ans = o_model
            agent.pretask = i
            print("----------------Merging two model --------------------")
            beta = 1.0 / (i + 1)
            wmodel, partialdataloader = fusing_by_deepdream_twomodel_online(tasknamelist, agent, args, [0, 1],
                                                                            current_taskid=agent.current_taskid,
                                                                            beta=beta)
            # beta = 1.0 / (i + 1)
            # for k in o_model.keys():
            #     ans[k] = p_model[k] * (1 - beta) + q_model[k] * beta  # Linear connector
            # agent.model.load_state_dict(ans)
        else:
            agent.train_task(train_loader, val_loader)
            obtaining_taskdream(i, agent.model, agent, tasknamelist)
        torch.save(agent.model.state_dict(), args.save + "task_{}_model.pth".format(i))
        # AfterTrain
        torch.save(agent.model.state_dict(), args.save + "runtime_model.pth".format(0))
        agent.after_train(train_loader)
        torch.cuda.empty_cache()

        # Evaluate
        acc_table[train_name] = OrderedDict()
        acc_table_train[train_name] = OrderedDict()
        for j in range(i + 1):
            val_name = task_names[j]

            print('validation split name:', val_name)
            val_data = val_dataset_splits[val_name] if not args.eval_on_train_set else train_dataset_splits[
                val_name]
            val_loader = torch.utils.data.DataLoader(val_data,
                                                     batch_size=args.batch_size, shuffle=False,
                                                     num_workers=args.workers)
            acc_table[val_name][train_name] = agent.validation(val_loader)
            recordavg_valacclist2[j].append(acc_table[val_name][train_name])
            print("**************************************************")
            print('training split name:', val_name)
            train_data = train_dataset_splits[val_name] if not args.eval_on_train_set else train_dataset_splits[
                val_name]
            train_loader = torch.utils.data.DataLoader(train_data,
                                                       batch_size=args.batch_size, shuffle=False,
                                                       num_workers=args.workers)
            acc_table_train[val_name][train_name] = agent.validation(
                train_loader)

            print("**************************************************")

        start_xaxis = 0
        for task in range(0, len(recordavg_valacclist2)):
            # ax.plot(range(start_xaxis,start_xaxis+len(tasktrainacclist[task])), np.stack(tasktrainacclist[task]),linestyle='-', color=color[task], label="task"+str(task))
            ax.plot(range(start_xaxis, start_xaxis + len(recordavg_valacclist2[task])),
                    np.stack(recordavg_valacclist2[task]),
                    linestyle='--', linewidth=1, color=color[task], label="task" + str(task))

            start_xaxis += 1
        plt.pause(0.01)
        plt.savefig('experiments.png')
        print('\n\n\n\n')
    return acc_table, task_names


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

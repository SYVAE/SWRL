import os
import sys
from collections import OrderedDict
from dataloaders.datasetGen import SplitGen, PermutedGen
from A1_CLmethod.CLlearner_IMGMMF.agent import CLlearner
from utils.utils import factory
from A1_CLmethod.common_args import get_args
from showlog import showlog
from A1_CLmethod.DRMGF import *
from A1_CLmethod.DeepDream_higherOrderV2 import *
from visualizing_dream_activation_step1 import Feature_recording
color=['red','#FF9800','#757575','#FFEB3B','#448AFF','#009688', '#8BC34A','#DCEDC8','#9ACD32','#F5DEB3','#40E0D0','#008080','#4682B4','#6A5ACD','#C0C0C0','#2E8B57'
       ,'#BC8F8F','#FFC0CB','#DA70D6','#FDF5E6','#87CEFA','blue','yellow','black','gray']




def run(args):

    if args.dataset == 'CIFAR100':
        cfg.imgSize = [32, 32]
        cfg.channel = 3
    elif args.dataset == 'TinyImageNet':
        cfg.imgSize = [64, 64]
        cfg.channel = 3
    else:
        print('Dataset is wrong')


    args.dreampath = args.save + "/dream/"
    tasktrainacclist1, taskvalacclist1, recordavg_trainacclist1, recordavg_valacclist1 = showlog(args.comparison_baseline)

    recordavg_valacclist2 = []
    # plt.style.use(['./SciencePlots/scienceplots/styles/science.mplstyle',
    #                './SciencePlots/scienceplots/styles/journals/ieee.mplstyle'])

    # fig, ax = plt.subplots()
    # ax.grid(True, linestyle='--', alpha=0.4)
    # # ax.legend(loc='lower right')
    # ax.set_title("continual valacc")
    # ax.set_xlabel('epoch)')
    # ax.set_ylabel('Acc$(\%)$')
    # plt.pause(0.01)
    # Prepare dataloaders
    train_dataset, val_dataset = factory('dataloaders', 'base', args.dataset)(args.dataroot, args.train_aug)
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
                    'dataset_source': args.dataset,
                    'BEHINDLAYER':args.BEHINDLAYER,
                    }
    task_names = sorted(list(task_output_space.keys()), key=int)
    print('Task order:', task_names)
    agent = CLlearner(agent_config,args,len(task_names))

    acc_table = OrderedDict()
    acc_table_train = OrderedDict()
    tasknamelist = []


    '''loading model and dream of the first model'''
    memory_static = torch.load(args.dreampath + "task{}_dream.pth".format(0 + 1), map_location="cuda:0")
    tmpdream = memory_static['dreaminput']
    label = memory_static['label']
    input_var = torch.autograd.Variable(tmpdream).cuda()
    recordavg_valacclist2.append([])
    featurehook = Feature_recording(agent.model, 0)
    task_batch_activationlist=[]
    initial_checkpoint = torch.load("{}/task_{}_model.pth".format(args.save, 1),
                                 map_location="cuda:0")
    weight_change=[]
    for i in range(1000):
        print("---------------loading model----------------------")
        print("{}/task_{}_model.pth".format(args.save, i+1))
        if not os.path.exists("{}/task_{}_model.pth".format(args.save, i+1)):
            break
        step_checkpoint = torch.load("{}/task_{}_model.pth".format(args.save, i+1),
            map_location="cuda:0")
        agent.model.load_state_dict(step_checkpoint)
        agent.model.eval()
        dif=0
        for n, p in agent.model.named_parameters():
            dif += torch.sum((p - initial_checkpoint[n]))
        weight_change.append(dif.detach().cpu().numpy())

        torch.cuda.empty_cache()
        print('''-------------recording the activation pattern about the dream-----------''')
        batch_layers_activationlist=[]
        with torch.no_grad():
            for batchidx in range(input_var.shape[0]):
                tmpinput = input_var[batchidx:(batchidx + 1), :, :, :]
                outputlist = agent.model.forward(tmpinput)
                _, prediction = outputlist['1'].max(dim=1)
                layers_activationlist=[]
                for key in featurehook.fea_in.keys():
                    normalization = featurehook.fea_in[key]
                    if normalization.shape[0] >= 64:
                        normalization_forlist = normalization[::normalization.shape[0] // 8]
                        # maxv = torch.max(normalization_forlist)
                        # minv = torch.min(normalization_forlist)
                        # normalization_forlist = (normalization_forlist - minv) / (maxv - minv)
                        layers_activationlist.append(normalization_forlist.cpu())
                    else:
                        normalization_forlist = normalization
                        # maxv = torch.max(normalization_forlist)
                        # minv = torch.min(normalization_forlist)
                        # normalization_forlist = (normalization_forlist - minv) / (maxv - minv)
                        layers_activationlist.append(normalization_forlist.cpu())
                batch_layers_activationlist.append(layers_activationlist)
        task_batch_activationlist.append(batch_layers_activationlist)

        with torch.no_grad():
            '''Test the performance on the first task'''
            val_name = task_names[0]
            print('validation split name:', val_name)
            val_data = val_dataset_splits[val_name] if not args.eval_on_train_set else train_dataset_splits[
                val_name]
            val_loader = torch.utils.data.DataLoader(val_data,
                                                     batch_size=args.batch_size, shuffle=False,
                                                     num_workers=args.workers)
            acc = agent.validation(val_loader)
            recordavg_valacclist2[0].append(acc)

        # start_xaxis = 0
        # for task in range(0, len(recordavg_valacclist2)):
        #     # ax.plot(range(start_xaxis,start_xaxis+len(tasktrainacclist[task])), np.stack(tasktrainacclist[task]),linestyle='-', color=color[task], label="task"+str(task))
        #     ax.plot(range(start_xaxis, start_xaxis + len(recordavg_valacclist2[task])),
        #             np.stack(recordavg_valacclist2[task]),
        #             linestyle='--', linewidth=1, color=color[task], label="task" + str(task))
        #
        #     start_xaxis += 1
        # plt.pause(0.01)
        # plt.savefig('experiments.png')

        torch.save(task_batch_activationlist, args.dreampath + "/realactivationlist.pth")
        np.save(args.dreampath +"/acclist.npy",np.stack(recordavg_valacclist2[0]))
        np.save(args.dreampath + "/weighchange.npy", np.stack(weight_change))
        print('\n\n\n\n')
    return acc_table, task_names



def demonstrate_dream_activation_coeff(args):
    # plt.style.use(['./SciencePlots/scienceplots/styles/science.mplstyle','./SciencePlots/scienceplots/styles/journals/ieee.mplstyle'])
    args.dreampath = args.save + "/dream/"
    acc=np.load(args.dreampath +"/acclist.npy")
    task_batch_activationlist=torch.load(args.dreampath + "/realactivationlist.pth")
    task_layer_activationlist=[]# task-batch-layer
    task_layer_activationlist_pair=[]
    for task in range(len(task_batch_activationlist)):
        task_layer_activationlist.append([])
        task_layer_activationlist_pair.append([])
        for layeridx in range(len(task_batch_activationlist[0][0])):
            avg_similarity=AverageMeter()
            task_layer_activationlist[task].append([])
            task_layer_activationlist_pair[task].append([])
            for batch in range(len(task_batch_activationlist[task])):
                base=task_batch_activationlist[0][batch][layeridx]
                base_task=task_batch_activationlist[task][batch][layeridx]
                cosine=torch.nn.functional.cosine_similarity(base,base_task,dim=0)
                avg_similarity.update(cosine)
            task_layer_activationlist[task][layeridx]=avg_similarity.avg
            task_layer_activationlist_pair[task][layeridx]=np.array([avg_similarity.avg,acc[task]-acc[0]])

    '''draw the activation similarity as the learning process going'''
    fig, ax = plt.subplots()
    for layeridx in range(len(task_batch_activationlist[0][0])):
        tmplist=[]
        for task in range(len(task_batch_activationlist)):
            tmplist.append(task_layer_activationlist[task][layeridx])
        ax.plot(range(0, len(tmplist)),
                np.stack(tmplist),
                linestyle='--', linewidth=4, marker='p', markersize=10, color=color[layeridx],label=layeridx)

    ax.grid(True, linestyle='--', alpha=0.4)
    ax.legend(loc='lower right')
    ax.set_xlabel('epoch)')
    ax.set_ylabel('similarity(\%)$')
    plt.savefig("similarity.png")
    plt.pause(0.01)


    '''draw the activation similarity as the learning process going'''
    fig, ax = plt.subplots()
    for layeridx in range(18,21):
        tmplist=[]
        for task in range(len(task_batch_activationlist)):
            tmplist.append(task_layer_activationlist_pair[task][layeridx])
        tmparray=np.stack(tmplist)
        ax.scatter(tmparray[:,0],tmparray[:,1],
               s=20, color=color[layeridx],label=layeridx)

    ax.grid(True, linestyle='--', alpha=0.4)
    ax.legend(loc='lower right')
    ax.set_xlabel('similarity)')
    ax.set_ylabel('acc(\%)$')
    plt.savefig("coeff.png")
    plt.show()


def demonstrate_dream_activation_coeff_(args):
    # plt.style.use(['./SciencePlots/scienceplots/styles/science.mplstyle','./SciencePlots/scienceplots/styles/journals/ieee.mplstyle'])
    args.dreampath = args.save + "/dream/"
    acc=np.load(args.dreampath +"/acclist.npy")
    task_batch_activationlist=torch.load(args.dreampath + "/realactivationlist.pth")
    task_activationlist=[]# task-batch-layer
    task_activationlist_pair=[]
    for task in range(len(task_batch_activationlist)):
        task_activationlist.append([])
        task_activationlist_pair.append([])
        avg_similarity = AverageMeter()
        for batch in range(len(task_batch_activationlist[task])):
            tmpbaselist=[]
            tmplist=[]
            for layeridx in range(len(task_batch_activationlist[0][0])):
                base=task_batch_activationlist[0][batch][layeridx]
                base_task=task_batch_activationlist[task][batch][layeridx]
                tmpbaselist.append(base)
                tmplist.append(base_task)
            cosine=torch.nn.functional.cosine_similarity(torch.cat(tmplist),torch.cat(tmpbaselist),dim=0)
            avg_similarity.update(cosine)
        task_activationlist[task]=avg_similarity.avg
        task_activationlist_pair[task]=np.array([avg_similarity.avg,(acc[task]-acc[0])/acc[0]])

    '''draw the activation similarity as the learning process going'''
    # fig, ax = plt.subplots()
    #
    # ax.plot(range(0, len(task_activationlist)),
    #         np.stack(task_activationlist),
    #         linestyle='--', linewidth=4, marker='p', markersize=5, color=color[layeridx])
    #
    # ax.grid(True, linestyle='--', alpha=0.4)
    # # ax.legend(loc='lower right')
    # ax.set_xlabel('Optimization times')
    # ax.set_ylabel('Similarity of neuron activation patterns')
    # plt.savefig("similarity.png")
    # plt.pause(0.01)


    '''draw the activation similarity as the learning process going'''
    fig, ax = plt.subplots()

    tmparray=np.stack(task_activationlist_pair)
    ax.scatter(tmparray[:,0],tmparray[:,1],s=20,c=tmparray[:,0],cmap='viridis')

    ax.grid(True, linestyle='--', alpha=0.4)
    ax.legend(loc='lower right')
    ax.set_xlabel('Similarity of neuron activation patterns')
    ax.set_ylabel('Performance degradation')
    plt.savefig("coeff.png")
    plt.show()



if __name__ == '__main__':
    args = get_args(sys.argv[1:])
    avg_final_acc = np.zeros(args.repeat)
    final_bwt = np.zeros(args.repeat)
    torch.cuda.set_device(args.gpuid[0])
    # Seed
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpuid[0])
    args.agent_type = "svd_based"
    args.agent_name = "svd_based"
    args.model_optimizer="Adam_NSPDR"
    args.model_name = "resnet18"
    args.model_type = "resnet"
    # args.comparison_baseline = "./outputs_svd/rehearsal/cifar100-10/baselinebidir_behind15_connector_newnullspace.log"
    SEED = args.seed
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    random.seed(SEED)
    torch.cuda.manual_seed(SEED)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    if torch.cuda.is_available():
        torch.cuda.manual_seed(SEED)
    args.save = "/home/descfly/Users/sy/A0_CL/A0_BaseCL_new_transfer/A2_Obtainedmodel/CIFAR100/random_stimulusCIFAR100_IMGMMF_2025-6-12-20-40-35/"
    acc_table, task_names = run(args)
    demonstrate_dream_activation_coeff_(args)



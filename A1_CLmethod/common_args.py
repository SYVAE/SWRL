import argparse
# from utils.args import add_management_args, add_experiment_args, add_rehearsal_args, add_backbone_args, ArgumentParser
def get_args(argv):
    # This function prepares the variables shared across demo.py
    parser = argparse.ArgumentParser()

    # add_management_args(parser)
    # add_experiment_args(parser)
    # add_backbone_args(parser)

    # for model-specific arguments.
    parser.add_argument('--alpha', type=float, default=1.,
                        help='base weight of the kd loss')
    parser.add_argument('--scale', type=str, default='linear', choices=['linear', 'const'],
                        help='scale with the task number.')


    parser.add_argument('--gpuid', nargs="+", type=int, default=[0],
                        help="The list of gpuid, ex:--gpuid 3 1. Negative value means cpu-only")
    parser.add_argument('--model_type', type=str, default='resnet_sparse',
                        help="The type (mlp|lenet|vgg|resnet) of backbone network")
    parser.add_argument('--model_name', type=str, default='resnet18_sparse',
                        help="The name of actual model for the backbone")

    parser.add_argument('--force_out_dim', type=int, default=0,
                        help="Set 0 to let the task decide the required output dimension")
    parser.add_argument('--agent_type', type=str,
                        default='svd_baseddr', help="The type (filename) of agent")
    parser.add_argument('--agent_name', type=str,
                        default='svd_baseddr', help="The class name of agent")

    parser.add_argument('--model_optimizer', type=str, default='Adam_DR_V2',
                        help="SGD|Adam|RMSprop|amsgrad|Adadelta|Adagrad|Adamax ...")

    parser.add_argument('--dataroot', type=str, default='./data/cifar/',
                        help="The root folder of dataset or downloaded data")
    parser.add_argument('--dataset', type=str, default='CIFAR100',
                        help="The root folder of dataset or downloaded data")
    parser.add_argument('--n_permutation', type=int, default=0,
                        help="Enable permuted tests when >0")
    parser.add_argument('--first_split_size', type=int, default=10)
    parser.add_argument('--other_split_size', type=int, default=10)
    parser.add_argument('--no_class_remap', dest='no_class_remap', default=False, action='store_true',
                        help="Avoid the dataset with a subset of classes doing the remapping. Ex: [2,5,6 ...] -> [0,1,2 ...]")  # class:we need to know specific class,other:no need to know specific class
    parser.add_argument('--train_aug', dest='train_aug', default=True, action='store_false',
                        help="Allow data augmentation during training")
    parser.add_argument('--rand_split', dest='rand_split', default=False, action='store_true',
                        help="Randomize the classes in splits")
    parser.add_argument('--workers', type=int, default=0,
                        help="#Thread for dataloader")
    parser.add_argument('--batch_size', type=int, default=128)

    parser.add_argument('--model_lr', type=float,
                        default=0.0005, help="Classifier Learning rate")
    parser.add_argument('--pretrained_modelpath',type=str,default='home/sunyi/.cache/modelscope/hub/models/google/vit-base-patch16-224-in21k/')

    # parser.add_argument('--route_lr', type=float,
    #                     default=0.01, help="Classifier Learning rate")
    parser.add_argument('--route_lr', type=float,
                        default=0.0005, help="Classifier Learning rate")
    parser.add_argument('--head_lr', type=float,
                        default=0.0005, help="Classifier Learning rate")
    parser.add_argument('--svd_lr', type=float, default=0.0005,
                        help="Classifier Learning rate")
    parser.add_argument('--bn_lr', type=float, default=0.0005,
                        help="Classifier Learning rate")
    parser.add_argument('--gamma', type=float, default=0.5,
                        help="Learning rate decay")
    parser.add_argument('--svd_thres', type=float,
                        default=1.0, help='reserve eigenvector')

    parser.add_argument('--momentum', type=float, default=0)

    parser.add_argument('--model_weight_decay',
                        type=float, default=1e-5)  # 1e-4

    parser.add_argument('--schedule', nargs="+", type=int, default=[1],
                        help="epoch ")

    parser.add_argument('--print_freq', type=float, default=10,
                        help="Print the log at every x iteration")
    parser.add_argument('--model_weights', type=str, default=None,
                        help="The path to the file for the model weights (*.pth).")

    parser.add_argument('--eval_on_train_set', dest='eval_on_train_set', default=False, action='store_true',
                        help="Force the evaluation on train set")
    parser.add_argument('--offline_training', dest='offline_training', default=False, action='store_true',
                        help="Non-incremental learning by make all data available in one batch. For measuring the upperbound performance.")
    parser.add_argument('--repeat', type=int, default=1,
                        help="Repeat the experiment N times")
    parser.add_argument('--incremental_class', dest='incremental_class', default=False, action='store_true',
                        help="The number of output node in the single-headed model increases along with new categories.")

    parser.add_argument('--with_head', dest='with_head', default=False, action='store_true',
                        help="whether constraining head")
    parser.add_argument('--reset_model_opt', dest='reset_model_opt', default=True, action='store_true',
                        help="whether reset optimizer for model at the start of training each tasks")
    parser.add_argument('--reg_coef', type=float, default=100,
                        help="The coefficient for ewc reg")


    '''my settings'''
    drexp_group=parser.add_argument_group('------my settings-----')
    # drexp_group.add_argument('---comparison_baseline',default="/home/sunyi/A7_ContinualLearning/A0_BaseCL/A0_baseline_result/connector/outputs_svd/rehearsal/cifar100-10/svd_epoch_80_bn32_lr1e-4_headlr1e-3_bnlr5e-4_svdlr5e-5_wdecay5e-5_regcoef_100_eigvec_gt_ada10_combine0.log",type=str)

    # drexp_group.add_argument('--comparison_baseline',
    #                          default="/home/sunyi/A7_ContinualLearning/A0_BaseCL/E1_basicassumption/weighted_fusionCL_sparse_2023-5-23-22-34-39/weightedfusioncl_epoch_5_bn32_lr1e-4_headlr1e-3_bnlr5e-4_svdlr5e-5_wdecay5e-5_regcoef_100_eigvec_gt_ada10_combine0.log",
    #                          type=str)
    #
    # drexp_group.add_argument('--comparison_baseline',
    #                          default="/home/sunyi/A7_ContinualLearning/A0_BaseCL/A0_baseline_result/connector/outputs_svd/rehearsal/cifar100-10/svd_epoch_80_bn32_lr1e-4_headlr1e-3_bnlr5e-4_svdlr5e-5_wdecay5e-5_regcoef_100_eigvec_gt_ada10_combine0.log",
    #                          type=str)
    drexp_group.add_argument('--comparison_baseline',
                             default="./A0_baseline_result/connector/outputs_svd/rehearsal/cifar100-10/svd_epoch_80_bn32_lr1e-4_headlr1e-3_bnlr5e-4_svdlr5e-5_wdecay5e-5_regcoef_100_eigvec_gt_ada10_combine0.log",
                             type=str)
    drexp_group.add_argument('--SCALINGvalue',default=1e-3,type=float)
    drexp_group.add_argument('--save',default='./tempmodel/')


    deepdream_group=parser.add_argument_group()
    deepdream_group.add_argument('--r_feature', type=float, default=0.05,
                        help='coefficient for feature distribution regularization')
    deepdream_group.add_argument('--first_bn_multiplier', type=float, default=10.,
                        help='additional multiplier on first bn layer of R_feature')
    deepdream_group.add_argument('--tv_l1', type=float, default=0.0, help='coefficient for total variation L1 loss')
    deepdream_group.add_argument('--tv_l2', type=float, default=0.0001, help='coefficient for total variation L2 loss')
    deepdream_group.add_argument('--lr', type=float, default=0.2, help='learning rate for optimization')
    deepdream_group.add_argument('--l2', type=float, default=0.00001, help='l2 loss on the image')
    deepdream_group.add_argument('--main_loss_multiplier', type=float, default=1.0,
                        help='coefficient for the main loss in optimization')
    deepdream_group.add_argument('--continual_dream',default=False)
    # deepdream_group.add_argument('--dreambatchsize',default=128,type=int)
    # deepdream_group.add_argument('--dreamsize', default=300, type=int)

    # deepdream_group.add_argument('--dreambatchsize', default=128, type=int)
    # deepdream_group.add_argument('--dreamsize', default=300, type=int)

    # deepdream_group.add_argument('--dreambatchsize', default=128, type=int)
    # deepdream_group.add_argument('--dreamsize', default=256, type=int)

    deepdream_group.add_argument('--dreambatchsize', default=200, type=int)
    deepdream_group.add_argument('--dreamsize', default=100, type=int)
    # deepdream_group.add_argument('--dreambatchsize', default=64, type=int)
    # deepdream_group.add_argument('--dreamsize', default=64, type=int)
    parser.add_argument("--debug",default=False,type=bool)
    deepdream_group.add_argument('--dreampath',type=str,default="/home/sunyi/A7_ContinualLearning/A0_BaseCL/E1_basicassumption/weighted_fusionCL_sparse_2023-5-23-22-34-39/dream/")

    metafusion_group=parser.add_argument_group()
    metafusion_group.add_argument("--Metalr",default=0.1,type=float)
    metafusion_group.add_argument("--temperature",default=1,type=float)
    metafusion_group.add_argument("--fastlearningShrinkFactor",default=0.5,type=float)
    metafusion_group.add_argument("--step",default=0,type=int)
    metafusion_group.add_argument("--BEHINDLAYER",default=10,type=int)
    metafusion_group.add_argument("--seed", default=0, type=int)
    metafusion_group.add_argument('--hippocampus_factor',default=0.5,type=float)
    metafusion_group.add_argument("--lambda_fusion",default=1,type=float)
    args = parser.parse_args(argv)
    return args

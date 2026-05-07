from A1_CLmethod.MetaGFgrad_CVPR_markov_pureMeta import *
from A1_CLmethod.Dreamloader import *


def fusing_by_deepdream_twomodel_online(current_task_names,agent,args,tasklist,current_taskid,beta,fusionepoch=40,
                                        recording_epochlevelacc=False,val_loader=None,recording_epochlevelacclist=None,recording_epochlevelacclistold=None,val_loader_old=None):


    dreamdatasets=DreamDatasets(agent.memory_stacklist,args.dreambatchsize)
    dataloader=DataLoader(dreamdatasets,batch_size=1,shuffle=True,collate_fn=my_collate)

    # dreamdatasets_mixed = DreamDatasets_mixed(agent.memory_stacklist)
    # dataloader_mixed = DataLoader(dreamdatasets_mixed, batch_size=args.dreambatchsize, shuffle=True, collate_fn=my_collate2)

    # obtaining the task-knowledge
    print("start fusing model: previoust taskid {} current taskid {}".format(current_taskid-1, current_taskid))
    print('Task order:', current_task_names)
    ##########################Dream fusion########################################

    assert agent.current_taskid>0
    fusionweight_model = MFweights_list(agent.model,previous_task=agent.current_taskid-1,currentask=agent.current_taskid,IMAGE_SIZE=32,SCALINGvalue=0.000001).cuda()
    fusion_paramslist=[]
    ####loading the meta-fusion-weight for different routes
    for i in range(0, 2):
        fusion_paramslist.append(
            {"params": fusionweight_model.scalinglist[i].parameters(), "initial_lr": args.Metalr, "lr": args.Metalr})


    Meta_OPtimizer = torch.optim.Adam(fusion_paramslist)
    epoch = fusionepoch
    stepSheduler_fusion = torch.optim.lr_scheduler.MultiStepLR(Meta_OPtimizer, [int(0.5 * epoch),int(0.75 * epoch)], gamma=0.1,
                                                               last_epoch=-1)

    optimizer = MetaGrad_MF(paraoptim=None,temperature=args.temperature,stepSheduler_fusion=stepSheduler_fusion,
                         tasknum=2,tasknames=current_task_names, criterion=nn.CrossEntropyLoss(),
                         meta_Optimizer=Meta_OPtimizer, inneriteration=epoch, args=args,recording_epochlevelacc=recording_epochlevelacc,recording_epochlevelacclistold=recording_epochlevelacclistold,
                            agent=agent,val_loader_old=val_loader_old,val_loader=val_loader,recording_epochlevelacclist=recording_epochlevelacclist)
    optimizer.beta=beta

    oldmodel=deepcopy(agent.modelist[0])
    optimizer.pc_backward_two(agent.modelist,oldmodel, fusionweight_model, dataloader, 1,agent,tasklist,None,None,None)
    # agent.model.load_state_dict(finalstate)
    oldmodel.cpu()
    del oldmodel
    torch.cuda.empty_cache()
    torch.cuda.empty_cache()

    # weight_model = MFweights_list(agent.model,previous_task=agent.current_taskid-1,currentask=agent.current_taskid,IMAGE_SIZE=32).cuda()
    # torch.save(fusionweight_model.state_dict(),args.save+"fusionweight_{}to{}.pth".format(agent.current_taskid-1,agent.current_taskid))

    return None,dataloader

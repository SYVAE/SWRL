import matplotlib.pyplot as plt
import numpy as  np
color=['red','#FF9800','#757575','#FFEB3B','#448AFF','#009688', '#8BC34A','#DCEDC8','#9ACD32','#F5DEB3','#40E0D0','#008080','#4682B4','#6A5ACD','#C0C0C0','#2E8B57'
       ,'#BC8F8F','#FFC0CB','#DA70D6','#FDF5E6','#87CEFA','blue','yellow','black','gray']


def showlog(logfile):
    with open(logfile, "r") as f:
        lines = f.readlines()
        tasktrainacclist=[]
        taskvalacclist = []
        currenttask=-1
        recordavg_trainacclist=[]
        recordavg_train=False
        recordavg_valacclist=[]
        recordavg_val=False
        for line in lines:
            if line.startswith("======================"): # a new task start
                ws = line.split(" ")
                taskid=ws[1]
                print(taskid)
                tasktrainacclist.append([])
                taskvalacclist.append([])
                recordavg_trainacclist.append([])
                recordavg_valacclist.append([])
                currenttask+=1

            if line.startswith(" * Train Acc"):
                ws = line.split(" ")
                acc=ws[-1].strip('\n')
                tasktrainacclist[currenttask].append(float(acc))
                # print(ws)
            if line.startswith(" * Val Acc"):
                if not (recordavg_val or recordavg_train):
                    ws = line.split(" ")
                    acc=ws[4].strip(',')
                    taskvalacclist[currenttask].append(float(acc))
                else:
                    ws = line.split(" ")
                    acc = float(ws[4].strip(','))
                    if recordavg_val:
                        recordavg_valacclist[taskid].append(acc)
                    else:
                        recordavg_trainacclist[taskid].append(acc)
                    recordavg_val=False
                    recordavg_train=False

            if line.startswith("validation split name"):
                recordavg_val=True
                ws = line.split(" ")
                taskid = int(ws[-1]) - 1
            if line.startswith("training split name"):
                recordavg_train = True
                ws = line.split(" ")
                taskid = int(ws[-1]) - 1

        # fig, ax = plt.subplots()
        # start_xaxis=0
        # for task in range(0,len(tasktrainacclist)):
        #     ax.plot(range(start_xaxis,start_xaxis+len(tasktrainacclist[task])), np.stack(tasktrainacclist[task]),linestyle='-', color=color[task], label="task"+str(task))
        #     ax.plot(range(start_xaxis, start_xaxis + len(taskvalacclist[task])), np.stack(taskvalacclist[task]),
        #             linestyle='--',linewidth=1, color=color[task], label="task" + str(task))
        #     start_xaxis+=len(tasktrainacclist[task])

        # ax.grid(True, linestyle='--', alpha=0.4)
        # # ax.legend(loc='lower right')
        # ax.set_title("continual learning")
        # ax.set_xlabel('epoch)')
        # ax.set_ylabel('Acc$(\%)$')
        # plt.savefig("comparison1.png")
        # plt.show()
        #
        # fig, ax = plt.subplots()
        # start_xaxis = 0
        # for task in range(0, len(recordavg_trainacclist)):
        #     # ax.plot(range(start_xaxis,start_xaxis+len(tasktrainacclist[task])), np.stack(tasktrainacclist[task]),linestyle='-', color=color[task], label="task"+str(task))
        #     ax.plot(range(start_xaxis, start_xaxis + len(recordavg_trainacclist[task])), np.stack(recordavg_trainacclist[task]),
        #             linestyle='--', linewidth=1, color=color[task], label="task" + str(task))
        #     if task==len(recordavg_trainacclist)-1:
        #         ax.plot(range(start_xaxis, start_xaxis + len(recordavg_trainacclist[task])),
        #                np.stack(recordavg_trainacclist[task]),
        #                linestyle='--', linewidth=1, marker='+',color=color[task], label="task" + str(task))
        #     start_xaxis += 1
        #
        # ax.grid(True, linestyle='--', alpha=0.4)
        # # ax.legend(loc='lower right')
        # ax.set_title("continual trainacc")
        # ax.set_xlabel('epoch)')
        # ax.set_ylabel('Acc$(\%)$')
        # plt.yticks([0,100,10])
        # plt.savefig("comparison1.png")
        # plt.pause(0.01)
        #
        # fig, ax = plt.subplots()
        # start_xaxis = 0
        # for task in range(0, len(recordavg_valacclist)):
        #     # ax.plot(range(start_xaxis,start_xaxis+len(tasktrainacclist[task])), np.stack(tasktrainacclist[task]),linestyle='-', color=color[task], label="task"+str(task))
        #     ax.plot(range(start_xaxis, start_xaxis + len(recordavg_valacclist[task])),
        #             np.stack(recordavg_valacclist[task]),
        #             linestyle='--', linewidth=1, color=color[task], label="task" + str(task))
        #     if task == len(recordavg_valacclist) - 1:
        #         ax.plot(range(start_xaxis, start_xaxis + len(recordavg_valacclist[task])),
        #                 np.stack(recordavg_valacclist[task]),
        #                 linestyle='--', linewidth=1, marker='+', color=color[task], label="task" + str(task))
        #     start_xaxis += 1
        #
        # ax.grid(True, linestyle='--', alpha=0.4)
        # # ax.legend(loc='lower right')
        # ax.set_title("continual valacc")
        # ax.set_xlabel('epoch)')
        # ax.set_ylabel('Acc$(\%)$')
        # plt.yticks([0, 100, 10])
        # plt.savefig("comparison1.png")
        # plt.show()
        return tasktrainacclist,taskvalacclist,recordavg_trainacclist,recordavg_valacclist

if __name__ == '__main__':
    plt.style.use(['./SciencePlots/scienceplots/styles/science.mplstyle','./SciencePlots/scienceplots/styles/journals/ieee.mplstyle'])
    # logfile1="./outputs_svd/rehearsal/cifar100-10/baselinebidir_purenullspace_epoch5.log"
    # logfile2="./outputs_svd/rehearsal/tiny/tiny_bidirmetatmp.log"
    # logfile2 = "./outputs_svd/rehearsal/cifar100-10/purenullspace_epoch5.log"

    fig, ax = plt.subplots()
    logfile1 = "./outputs_svd/rehearsal/tiny/baseline_tiny_nullspace.log"
    logfile2 = "./outputs_svd/rehearsal/tiny/tiny_bidirnullspacetmp.log"
    tasktrainacclist1,taskvalacclist1,recordavg_trainacclist1,recordavg_valacclist1=showlog(logfile1)
    tasktrainacclist2, taskvalacclist2, recordavg_trainacclist2, recordavg_valacclist2 = showlog(logfile2)


    Steps=len(recordavg_valacclist1)
    avgACClist=[]
    avgACClist1 = []
    for s in range(0,Steps):
        tmpacclist=[]
        for task in range(0, s+1):
            tmpacclist.append(recordavg_valacclist1[task][s-task])
        avgacc=np.mean(np.stack(tmpacclist))
        avgACClist.append(avgacc)

    for s in range(0,Steps):
        tmpacclist=[]
        for task in range(0, s+1):
            tmpacclist.append(recordavg_valacclist2[task][s-task])
        avgacc=np.mean(np.stack(tmpacclist))
        avgACClist1.append(avgacc)

    logfile1 = "./outputs_svd/rehearsal/cifar100-10/Connector.log"
    logfile2 = "./outputs_svd/rehearsal/cifar100-10/Split2MetaFusion.log"
    tasktrainacclist1, taskvalacclist1, recordavg_trainacclist1, recordavg_valacclist1 = showlog(logfile1)
    tasktrainacclist2, taskvalacclist2, recordavg_trainacclist2, recordavg_valacclist2 = showlog(logfile2)

    Steps_cifar = len(recordavg_valacclist1)
    avgACClist_cifar = []
    avgACClist1_cifar = []
    for s in range(0, Steps_cifar):
        tmpacclist = []
        for task in range(0, s + 1):
            tmpacclist.append(recordavg_valacclist1[task][s - task])
        avgacc = np.mean(np.stack(tmpacclist))
        avgACClist_cifar.append(avgacc)

    for s in range(0, Steps_cifar):
        tmpacclist = []
        for task in range(0, s + 1):
            tmpacclist.append(recordavg_valacclist2[task][s - task])
        avgacc = np.mean(np.stack(tmpacclist))
        avgACClist1_cifar.append(avgacc)


    ax.plot(range(0, Steps),
                np.stack(avgACClist),
                linestyle='-', linewidth=2, color=color[0],label="NSP on TinyImageNet")
    ax.plot(range(0, Steps),
            np.stack(avgACClist1),
            linestyle='--', linewidth=2, color=color[0],label="TPNSP on TinyImageNet")

    ax.plot(range(0, Steps_cifar),
            np.stack(avgACClist_cifar),
            linestyle='-', linewidth=2, color="blue",label="NSP on CIFAR")
    ax.plot(range(0, Steps_cifar),
            np.stack(avgACClist1_cifar),
            linestyle='--', linewidth=2, color="blue",label="TPNSP on CIFAR")


    ax.grid(True, linestyle='--', alpha=0.4)
    ax.legend(loc='upper right')
    ax.set_title("The variation of accuracy in continual learning process")
    ax.set_xlabel('Learning steps')
    ax.set_ylabel('Avegrage valacc$(\%)$')
    plt.savefig("Ablation.png")
    plt.show()
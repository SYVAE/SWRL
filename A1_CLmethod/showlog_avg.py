import matplotlib.pyplot as plt
import numpy as  np
from matplotlib.pyplot import legend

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
                taskid = int(ws[-1])
            if line.startswith("training split name"):
                recordavg_train = True
                ws = line.split(" ")
                taskid = int(ws[-1])


        return tasktrainacclist,taskvalacclist,recordavg_trainacclist,recordavg_valacclist

if __name__ == '__main__':
    # plt.style.use(['./SciencePlots/scienceplots/styles/science.mplstyle','./SciencePlots/scienceplots/styles/journals/ieee.mplstyle'])

    # logfile1 = "/home/descfly/Users/sy/A1_unified-continual-learning/outputs_svd/rehearsal/rmnist/rmnist_DRNSP_seed2.log"
    # logfile2 = "/home/descfly/Users/sy/A1_unified-continual-learning/outputs_svd/rehearsal/rmnist-fusion/rmnist_DRNSP_seed2.log"

    logfile1 = "/home/descfly/Users/sy/A1_unified-continual-learning/outputs_svd/rehearsal/core50-fusion/core50_DRNSP_seed2.log"
    logfile2 = "/home/descfly/Users/sy/A1_unified-continual-learning/outputs_svd/rehearsal/core50_threshold5/core50_DRNSP_seed2.log"

    tasktrainacclist1,taskvalacclist1,recordavg_trainacclist1,recordavg_valacclist1=showlog(logfile1)
    tasktrainacclist2, taskvalacclist2, recordavg_trainacclist2, recordavg_valacclist2 = showlog(logfile2)
    fig, ax = plt.subplots()
    start_xaxis = 0


    '''calculating avg acc'''
    avgacclist1=[]
    avgacclist2=[]
    for task in range(0,len(recordavg_valacclist1)):

        tmplist=[]

        for i in range(0,task+1):
            print(len(recordavg_valacclist1[i]), task)
            tmplist.append(recordavg_valacclist1[i][task-i])
        # print(len(recordavg_valacclist1), task)

        avgacc=np.mean(np.stack(tmplist))
        avgacclist1.append(avgacc)

    for task in range(0, len(recordavg_valacclist2)):

        tmplist = []
        for i in range(0, task+1):
            tmplist.append(recordavg_valacclist2[i][task-i])
        avgacc = np.mean(np.stack(tmplist))
        avgacclist2.append(avgacc)


    ax.plot(range(0,  len(avgacclist1)),
            np.stack(avgacclist1),
            linestyle='-', linewidth=4,  marker='p',markersize=15,color='b',label="DRNSP")

    ax.plot(range(0, len(avgacclist2)),
            np.stack(avgacclist2),
            linestyle='-', linewidth=4, marker='p', markersize=15, color='g',label="NSP")


    ax.grid(True, linestyle='--', alpha=0.4)
    ax.legend(loc='lower right')
    ax.set_title("continual valacc")
    ax.set_xlabel('epoch)')
    ax.set_ylabel('Acc$(\%)$')
    plt.savefig("comparison1.png")
    plt.show()
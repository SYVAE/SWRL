import matplotlib.pyplot as plt
import numpy as  np
# import scienceplots
import matplotlib as mpl
import os
from A1_CLmethod.Train_utils import AverageMeter
from matplotlib.pyplot import MultipleLocator
#从pyplot导入MultipleLocator类，这个类用于设置刻度间隔

# mpl.rcParams['text.usetex']=True

color=['red','#FF9800','#757575','#FFEB3B','#448AFF','#009688', '#8BC34A','#DCEDC8','#9ACD32','#F5DEB3','#40E0D0','#008080','#4682B4','#6A5ACD','#C0C0C0','#2E8B57'
       ,'#BC8F8F','#FFC0CB','#DA70D6','#FDF5E6','#87CEFA','blue','yellow','black','gray']

def loading_resofoneexp_BWT(rootpath,ax,linewidth=5,color='green',linestyle='-',label="BWT",marker='o',markersize=2):
    baselinepath = rootpath
    folderlist =baselinepath
    BWTlist = []
    tasknum=0

    baselineFile = os.path.join(baselinepath, folderlist, "recordavg_valacclist2.npy")  #numtask*numtask
    acclist = np.load(baselineFile)
    tasknum=acclist.shape[0]
    BWTlist_oneseed=[]
    BWTlist_oneseed.append(0)
    for task in range(1,acclist.shape[0]):
        bwt_avg=AverageMeter()
        for i in range(0,task):
        # for i in range(0, 1):
            bwt_i=acclist[i][task]-acclist[i][i]
            bwt_avg.update(bwt_i)
        BWTlist_oneseed.append(bwt_avg.avg)
    print(acclist)
    print("BWT:{}".format(BWTlist_oneseed))
    BWTlist.append(BWTlist_oneseed)
    ACCmatrix = np.stack(BWTlist)
    meanAcc = np.mean(ACCmatrix, axis=0)
    varAcc = np.var(ACCmatrix, axis=0)
    upAcc = meanAcc + np.sqrt(varAcc)
    downAcc = meanAcc - np.sqrt(varAcc)
    # upAcc = gaussian_filter1d(upAcc, 1)
    # downAcc = gaussian_filter1d(downAcc, 1)
    # print(meanAcc)
    ax.plot(np.array(range(0, len(meanAcc))), meanAcc, linestyle, color=color, linewidth=linewidth, label=label, marker=marker,
            markersize=markersize, alpha=0.6,markeredgecolor='black')
    ax.fill_between(np.array(range(0, len(meanAcc))), upAcc, downAcc, color=color, alpha=0.4)
    ax.grid(True, linestyle='--', alpha=0.4)

    return BWTlist,tasknum

def loading_resofoneexp_Overallperformance(rootpath,ax,linewidth=5,color='green',linestyle='-',label="OverallPerformance",marker='o',markersize=2):
    baselinepath = rootpath
    folderlist = baselinepath
    ACClist = []
    tasknum=0

    baselineFile = os.path.join(baselinepath, folderlist, "recordavg_valacclist2.npy")  #numtask*numtask
    acclist = np.load(baselineFile)
    tasknum=acclist.shape[0]
    ACClist_oneseed=[]
    for task in range(0,acclist.shape[0]):
        acc_avg=AverageMeter()
        for i in range(0,task+1):
            acc_i=acclist[i][task]
            acc_avg.update(acc_i)
        ACClist_oneseed.append(acc_avg.avg)
    # print(acclist)
    print("ACC:{}".format(ACClist_oneseed))
    ACClist.append(ACClist_oneseed)

    ACCmatrix = np.stack(ACClist)
    meanAcc = np.mean(ACCmatrix, axis=0)
    varAcc = np.var(ACCmatrix, axis=0)
    upAcc = meanAcc +np.sqrt(varAcc)
    downAcc = meanAcc - np.sqrt(varAcc)
    # upAcc = gaussian_filter1d(upAcc, 1)
    # downAcc = gaussian_filter1d(downAcc, 1)
    # print(meanAcc)
    ax.plot(np.array(range(0, len(meanAcc))), meanAcc, linestyle, color=color, linewidth=linewidth, label=label, marker=marker,
            markersize=markersize, alpha=0.6,markeredgecolor='black')
    ax.fill_between(np.array(range(0, len(meanAcc))), upAcc, downAcc, color=color, alpha=0.4)
    ax.grid(True, linestyle='--', alpha=0.4)

    return ACClist,tasknum


if __name__ == '__main__':
    # print(plt.style.available)
    # plt.style.use(['nature'])
    # Pathlist = [
    #     "/home/descfly/Users/sy/A0_BaseCL_new_transfer/tempmodel/svd_thresh_ablation/5/",
    #     "/home/descfly/Users/sy/A0_BaseCL_new_transfer/tempmodel/svd_thresh_ablation/2/",
    #     "/home/descfly/Users/sy/A0_BaseCL_new_transfer/tempmodel/svd_thresh_ablation/1/"]

    Pathlist = [
        "/home/sunyi/workspace/A0_CIFAR100_TIL _WZW/tempmodel/TinyImageNet_IMGMMF_seed0_dreamsize200_2025-11-13-20-15-38",
        "/home/sunyi/workspace/A0_CIFAR100_TIL _WZW/tempmodel/TinyImageNet_IMGMMF_seed0_dreamsize200_2025-11-13-20-17-7/"]
    labellist = ["Meta", "LF","1","0.5"]
    colorlist = ['#9BBBE1', '#93C8C0','#9D9EA3',"#95BCE5"]
    markerlist1 = ['o', 'p','o','o','o']
    markerlist2 = ['o', 'p','o','o','o']

    fig, axlist = plt.subplots(nrows=2,ncols=1,dpi=300,sharex=True,sharey=False)
    plt.subplots_adjust(left=None, bottom=None, right=None, top=None,
                        wspace=None, hspace=0.05)#调整子图之间的位置
    #################################################Over all performance##################
    ax = axlist[0]
    for i in range(0, len(Pathlist)):
        _, tasknum = loading_resofoneexp_Overallperformance(Pathlist[i], ax, linewidth=1, color=colorlist[i],
                                                            marker=markerlist2[i], markersize=3, label=labellist[i])

    # 把y轴的主刻度设置为10的倍数
    tasknum=10
    my_x_ticks = np.arange(0, tasknum, 1)
    my_y_ticks = np.arange(75, 91, 5)
    ax.set_xticks(my_x_ticks)
    ax.set_yticks(my_y_ticks)
    ax.tick_params(axis='y', labelsize=5)
    ax.tick_params(axis='x', labelsize=5)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=10)
    # ax.set_xlabel('Learning stage', fontsize=7, rotation=0, labelpad=0)
    ax.set_ylabel('Overall Accuracy$(\%)$', fontsize=5,labelpad=5)
    ax.spines['right'].set_color('none')
    ax.spines['top'].set_color('none')
    legend_font = {
        'family': 'Arial',  # 字体
        'style': 'normal',
        'size': 5,  # 字号
        'weight': "normal",  # 是否加粗，不加粗
    }
    ax.grid(False)
    ax.legend(loc='upper right', prop=legend_font)

    ####################################
    ax=axlist[1]
    for i in range(len(Pathlist)):
        _,tasknum=loading_resofoneexp_BWT(Pathlist[i],ax,linewidth=1,color=colorlist[i],
                                                marker=markerlist1[i],markersize=3,label=labellist[i])
    # ax.legend(loc='lower right')
    # 把y轴的主刻度设置为10的倍数
    # my_x_ticks = np.arange(0, tasknum, 1)
    my_y_ticks = np.arange(-10,1, 2)
    ax.set_yticks(my_y_ticks)
    ax.tick_params(axis='y', labelsize=5)
    ax.tick_params(axis='x', labelsize=5)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=10)
    ax.set_xlabel('Learning stage', fontsize=7, rotation=0, labelpad=0)
    # ax.set_xlabel('Learning stage',fontsize=7, rotation=0, ha='right', va='top',labelpad=0)#精确一点坐标轴标签距离坐标轴的位置，你可以借助pad参数调整
    ax.set_ylabel('Backward Transfer metric$(\%)$',fontsize=5,labelpad=0)
    #表示水平方向的位置，这个水平方向指的是平行坐标轴的方向，即Y轴的ha表示标签在平行于y轴方向上在左、右或中间哪个位置，坐标轴原点为左。
#va的参数选择有’top’, ‘bottom’, ‘center’, ‘baseline’,‘center_baseline’。
#表示垂直方向的位置，同样的这里的垂直方向指的也是垂直于坐标轴的方向，靠近坐标轴称top，远离坐标轴接近figure边界称bottom。
    ax.spines['right'].set_color('none')
    ax.spines['top'].set_color('none')
    ax.grid(False)
    # plt.savefig("differentlambda_comparison.png")
    plt.show()
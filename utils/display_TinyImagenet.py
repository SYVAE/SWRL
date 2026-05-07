import torchvision.utils as vutils
from utils.utils import factory
from dataloaders.datasetGen import SplitGen, PermutedGen
from common_args import get_args
import sys
import torch
import torch.utils.data
from fast_pytorch_kmeans import KMeans


if __name__ == '__main__':

    args = get_args(sys.argv[1:])
    args.dataset="TinyImageNet"
    args.dataroot="./data/tiny-imagenet-200/"
    train_dataset, val_dataset = factory(
        'dataloaders', 'base', args.dataset)(args.dataroot, args.train_aug)
    train_dataset_splits, val_dataset_splits, task_output_space = SplitGen(train_dataset, val_dataset,
                                                                           first_split_sz=args.first_split_size,
                                                                           other_split_sz=args.other_split_size,
                                                                           rand_split=args.rand_split,
                                                                           remap_class=not args.no_class_remap)
    task_names = sorted(list(task_output_space.keys()), key=int)

    taskid=0
    train_name = task_names[taskid]

    train_loader = torch.utils.data.DataLoader(train_dataset_splits[train_name],
                                               batch_size=1, shuffle=True,
                                               num_workers=args.workers)



    realimg_representationlist = []
    realimg_list = []
    batchlist = []
    targetslist = []
    args.dreamsize=20
    targets = torch.LongTensor([taskid for _ in range(args.dreamsize)]).to('cuda')

    total_num=0
    classnum=8
    sample_perclass = targets.shape[0] // classnum
    for c in range(0, classnum):
        if c == (classnum - 1):
            targets[c * sample_perclass:] = torch.LongTensor([c]).to('cuda')
            targetslist.append(targets[c * sample_perclass:])
        else:

            targets[c * sample_perclass:(c + 1) * sample_perclass] = torch.LongTensor([c]).to('cuda')
            targetslist.append(targets[c * sample_perclass:(c + 1) * sample_perclass])

    for c in range(0, classnum):
        realimg_list.append([])
    with torch.no_grad():
        for i, (inputs_, target, task) in enumerate(train_loader):
            target = target.cuda()
            for c in range(0, classnum):
                mask = target == c
                if mask.sum():
                    # realimg_list[c].append(inputs_[mask, :, :, :].cpu())

                    if len(realimg_list[c]):
                        if c==(classnum-1):
                            if not (torch.cat(realimg_list[c],dim=0)).shape[0]>=(targets.shape[0]-(classnum-1)*sample_perclass):
                                realimg_list[c].append(inputs_[mask, :, :, :].cpu())
                                total_num += mask.sum()
                        else:
                            if not (torch.cat(realimg_list[c],dim=0)).shape[0]>=sample_perclass:
                                realimg_list[c].append(inputs_[mask, :, :, :].cpu())
                                total_num += mask.sum()
                    else:
                        realimg_list[c].append(inputs_[mask, :, :, :].cpu())
                        total_num += mask.sum()


                if total_num>=args.dreamsize:
                    tmprealimg_list=[]
                    for c in range(0, classnum):
                        tmprealimg_list.append([])

                    for c in range(0, classnum):
                        tmprealimg_list[c] = torch.cat(realimg_list[c], dim=0)

                    batch_img = torch.cat(tmprealimg_list, dim=0)
                    vutils.save_image(batch_img,
                                      '{}.png'.format(taskid + 1),
                                      normalize=True, scale_each=True, nrow=int(10))

                    break
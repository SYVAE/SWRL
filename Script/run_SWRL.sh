#!/usr/bin/env bash
# difference: the way to update covariance
cd ..
GPUID=0
REPEAT=1
dreamsize=20
dreambatchsize=100
ewc=300
############################################
#OUTDIR=outputs_svd/rehearsal/cifar100-10
OUTDIR=outputs_svd/rehearsal/tiny-imagenet
mkdir -p $OUTDIR


dreamsize_v=32
python -u main_SWRL.py --dataroot ./data/tiny-imagenet-200/ --schedule 30 60 5 --pretrained_modelpath "/home/sunyi/.cache/modelscope/hub/models/google/vit-base-patch16-224-in21k" \
--reg_coef $ewc --model_lr 5e-5 \
--head_lr 1e-3 --svd_lr 5e-5 --bn_lr 5e-4 --gamma 0.5  --svd_thres 1 --model_weight_decay 5e-5   --dataset TinyImageNet \
--gpuid $GPUID --repeat $REPEAT  --model_optimizer Adam_NSPDR --force_out_dim 0 \
--first_split_size 8 --other_split_size 8  --batch_size 8 --model_name ViT_B16 --model_type ViT \
 --dreambatchsize $dreambatchsize --BEHINDLAYER 15 --r_feature 0.05 --seed 0 --debug False \
 --dreamsize $dreamsize_v | tee ${OUTDIR}/SWRL_s0_seed0_exp_tiny.log

# Sharp-Wave Ripples Learning: A Bio-Inspired Incremental Learning Method

This is an implementation of SWRL in Domain-incremental learning and Task-incremental learning settings

## Abstract

The primary challenge in incremental learning for deep neural networks (DNNs) lies in balancing memory stability with learning plasticity as they in-
crementally acquire new knowledge. Existing incremental learning methods typically require storing portions of old datasets or relying on special-
ized network architectures to achieve learning without forgetting. Recent neuroscience findings reveal that hippocampal sharp-wave ripples play crit-
ical roles in consolidating neocortex memory by internally triggering the reactivation of spontaneous neural circuits without external stimulus. Inspired
by this biological mechanism, we propose an incremental learning method termed Sharp-Wave Ripples Learning (SWRL), a novel incremental learn-
ing framework composed of two functionally complementary modules: a neocortex-like network for long-term memory and a hippocampus-like model
for rapid new-knowledge encoding. SWRL continuously integrates newly acquired knowledge from the hippocampus-like module into the neocortex-
like network via a meta-weighted memory integration mechanism guided by internally generated SWR-like signals. Our framework is task-agnostic,
architecture-agnostic, and buffer-free. Experimental results on multiple public benchmarks demonstrate that SWRL achieves superior incremental learning performance under various scenarios across diverse DNN architectures, requiring no access to previous data or modifications to the base architecture.

![image-20260507213219023](README.assets/image-20260507213219023.png)

**Figure 2:** Overview of the proposed Sharp-Wave Ripples Learning (SWRL). (a) Biological mechanism. During offline brain states such as rest or sleep, newly formed memories in the hippocampus are gradually integrated into the neocortex. This process, known as systems memory consolidation, is facilitated by the synchronized reactivation of the hippocampus and neocortex, which is assumed to be triggered by events called sharp-wave ripples (SWRs). (b)-(c) Framework. The pipeline of the proposed SWRL method.

![image-20260507213313930](README.assets/image-20260507213313930.png)

**Figure 1:** Superior performance and broad applicability of the proposed SWRL across three typical scenarios: task-incremental, class-incremental, and domain-incremental learning. The top-left section briefly illustrates the pipeline for meta-weighted memory integration and consolidation guided by SWR-like signals.



## Datasets

### 1. CORE-50

core50_128x128

├── s1
├── s10
├── s11
├── s2
├── s3
├── s4
├── s5
├── s6
├── s7
├── s8
└── s9

(链接: https://pan.baidu.com/s/1EW8Fj82mST2Q98s47r3uRg?pwd=8xqe  extraction code: 8xqe)

Moving the datasets to the ./data directory and renamed it as 'core50_128x128'

### 2.TinyImageNet

tiny-imagenet-200
│   ├── test
│   ├── train
│   ├── val
│   ├── wnids.txt
│   └── words.txt

(链接:https://pan.baidu.com/s/15IoT8YTLNmmnZqOtmiVnNw?pwd=hx7b 提取码: hx7b，在data文件夹里面)

Moving the datasets to the ./data directory and renamed it as 'tiny-imagenet-200'

## Experimental results(Domain-incre, CORE-50 using VIT-16B)

#### 1. Preparing your pretrained models

Loading pretrained model from Modelscope(https://www.modelscope.cn/models/google/vit-base-patch16-224-in21k)

```python
modelscope download --model google/vit-base-patch16-224-in21k
```

You can find the model directory: '/home/XX/.cache/modelscope/hub/models/google/vit-base-patch16-224-in21k'

#### 2. Script of training SWRL

```
cd ./scripts
source activate your_env_name
./SWRL_core_ViT.sh.sh # replacing the pretrained_modelpath with your local path
```

![image-20260507213522580](README.assets/image-20260507213522580.png)

## Experimental results(Task-incre, tiny-imagenet-200 using VIT-16B)

#### 1. Preparing your pretrained models

Loading pretrained model from Modelscope(https://www.modelscope.cn/models/google/vit-base-patch16-224-in21k)

```python
modelscope download --model google/vit-base-patch16-224-in21k
```

You can find the model directory: '/home/XX/.cache/modelscope/hub/models/google/vit-base-patch16-224-in21k'

#### 2. Script of training SWRL

```
cd ./scripts
source activate your_env_name
./SWRL_core_ViT.sh.sh # replacing the pretrained_modelpath with your local path
```


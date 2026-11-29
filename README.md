# 运动健康数据实践

温鑫 · 2026 年 11 月

这里放了三个我用 Python 做的小项目。都是运动健康方向的数据：一个来自我参与写过的两篇科普文章，另外两个是 UCI 的公开数据集，从数据探索一路做到动作分类模型。之所以放在一起，是因为做着做着发现它们在回答同一个问题——数据怎么讲，才算讲清楚了。

## 项目一：把文章里的数据画出来

我参与编写的两篇「国体智慧」公众号文章里，引用了不少带出处的科研数据。我挑了其中 16 条整理成 CSV，画了三张图。

- 三套采集设备的采样率差了一个量级：测力台 1000–2000 Hz，光捕 100–250 Hz，肌电 ≥1000 Hz。不同步的话根本没法放一起比。
- 步频提高约 10%，髌股关节峰值受力下降约 14%（Lenhart 2014）。
- 深蹲研究里，运动学最对称、肌电最不对称——但原文只给了排序，没给数值，所以我画的是等级图，没有替它编百分比。

细节在 [project-a-science-viz](project-a-science-viz/README.md)。不需要额外数据，直接能跑。

## 项目二：UCI HAR 数据上手

用的是 UCI 手机上的人体活动识别数据集：30 个人、走路/上下楼/坐/站/躺六类、561 维特征。我把 train 和 test 合起来（共 10,299 条），做了标签映射、分组统计和三张图。

跑完有两个结果挺出乎我意料：六类活动的样本量其实差不多（1406–1944），但每个人贡献的数据量差得不少（280–410）；还有我一直以为 tBodyAcc-mean()-X 这种常用特征区分度会很明显，结果六类上它都挤在 0.26–0.29 之间。

细节在 [project-b-uci-har](project-b-uci-har/README.md)。数据要自己下载，教程在项目的 data/ 目录里。

## 项目三：训练一个动作分类模型

同样用 UCI HAR，但这次不是看图，是让模型自己判断动作。按官方划分用 21 人训练、9 人测试，随机森林跑出来准确率 92.87%（基线只有 18.2%），宏平均 F1 0.9271。

坐着和站着最容易混，下楼有时被认成上楼。还有个没想到的事：看特征重要性，模型最依赖的几乎全是重力加速度和"与重力方向夹角"这类特征，不是我直觉以为的身体加速度大小——它其实在靠"身体朝哪个方向、倾斜多少"判断动作。

细节在 [project-c-har-classifier](project-c-har-classifier/README.md)。数据和项目二共用一份，放在哪个项目的 data/ 里都能跑。

## 怎么跑

```bash
pip install -r requirements.txt
cd project-a-science-viz && python analysis.py
cd ../project-b-uci-har && python analysis.py
cd ../project-c-har-classifier && python analysis.py
```

三个脚本都加了注释，我写的时候是照着"以后自己回来看也能看懂"的标准写的。

## 一点说明

项目一的数字都是从公开发表的文献和行业资料里摘的，出处写在 evidence.csv 的 source 列里，我没有做过原始实验；项目二和三是公开数据集的练习，不是我自己采集的。这几点我在各自 README 里也写了。

数据文件（.txt）没有传上来，UCI 那 8 个文件有 80 多 MB，而且本来就是公开的，想复核的人自己下载就行。

## English summary

Three small Python projects on sports-health data. The first re-visualizes sourced figures from two popular-science articles I co-wrote — including sampling-rate ranges across force plates, motion capture and EMG, and a ~10% step-rate / ~14% patellofemoral-load relationship. Where a source gives only a qualitative ranking, I kept it qualitative rather than inventing numbers. The second is an exploratory analysis of the public UCI HAR smartphone dataset (30 subjects, six activities, 561 features): merging train/test, grouping, and three figures. One finding I did not expect: class counts are fairly balanced, but per-subject counts vary a lot, and a commonly used acceleration feature barely separates the six activities. The third trains a random-forest classifier on the same dataset using the official subject-wise split (21 train / 9 test subjects): 92.9% accuracy against an 18.2% baseline, with sitting/standing the most confusable pair — and, unexpectedly, gravity-related features dominating feature importance rather than body acceleration magnitude.

# 数据放这里

`analysis.py` 需要下面 8 个文件直接放在这个目录里：

```
X_train.txt   y_train.txt   subject_train.txt
X_test.txt    y_test.txt    subject_test.txt
features.txt  activity_labels.txt
```

## 怎么拿到数据

1. 打开 https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones
2. 点右侧 Download → Download Dataset（有时要简单注册一下）
3. 解压后进入 `UCI HAR Dataset/`：
   - 把 `train/` 和 `test/` 里的 .txt 全部复制到这个目录
   - `features.txt` 和 `activity_labels.txt` 在数据集根目录，也复制过来
4. 最后这个目录里应该直接看到上面 8 个文件，不用保留子文件夹

## 为什么没把数据传上来

这 8 个文件加起来 80 多 MB，而且 UCI 本来就是公开的，想复核的人自己下载就行。`.gitignore` 里已经排除了 .txt，所以就算本地放着也不会被传上去。

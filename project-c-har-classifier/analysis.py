# -*- coding: utf-8 -*-
"""
用 UCI HAR 公开数据集做一个 6 类动作分类器。

在此之前项目 B 只是把数据看了一遍（EDA），这次往前走一步：
用带标签的数据训练模型，再看它在没见过的人身上能不能认对动作。

为什么用官方的 train/test 划分：
UCI 已经按受试者分好了——21 个人训练，9 个人测试。测试的人模型没见过，
这样报出来的准确率才接近真实使用时"换个人也能用"的情况。
如果把所有人的数据打乱再切，同一个人的动作会同时出现在训练和测试里，
分数会虚高，自己骗自己。

运行：python analysis.py
"""
import os
import sys

try:
    import pandas as pd
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.dummy import DummyClassifier
    from sklearn.metrics import (confusion_matrix, classification_report,
                                 accuracy_score, f1_score)
except ImportError as e:
    print("缺少依赖，请先运行：pip install -r ../requirements.txt")
    print("详细信息：", e)
    sys.exit(1)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "output")
os.makedirs(OUT, exist_ok=True)
NAVY, TEAL, ORANGE, GREY = "#1F3A5F", "#2E7D7B", "#E07B39", "#8A97A6"

ACTIVITIES = {
    1: "走路", 2: "上楼", 3: "下楼", 4: "坐着", 5: "站着", 6: "躺着",
}
LABELS = [ACTIVITIES[i] for i in range(1, 7)]


def find_data_dir():
    """数据放哪都行：先看本项目 data/，再看项目 B 的 data/（同一个仓库共用一份）。"""
    here = os.path.join(BASE, "data")
    sibling = os.path.abspath(os.path.join(BASE, "..", "project-b-uci-har", "data"))
    required = ["X_train.txt", "y_train.txt", "X_test.txt", "y_test.txt", "features.txt"]
    for d in (here, sibling):
        if all(os.path.exists(os.path.join(d, f)) for f in required):
            return d
    print("找不到 UCI HAR 的 .txt 文件。")
    print("请按 data/README.md 下载 8 个文件，放进 project-c-har-classifier/data/ 或 project-b-uci-har/data/ 都可以。")
    sys.exit(1)


def load_data(data_dir):
    """读官方 train/test，保留原来的划分，不混在一起。"""
    X_train = pd.read_csv(os.path.join(data_dir, "X_train.txt"), sep=r"\s+", header=None)
    y_train = pd.read_csv(os.path.join(data_dir, "y_train.txt"), sep=r"\s+", header=None)[0]
    X_test = pd.read_csv(os.path.join(data_dir, "X_test.txt"), sep=r"\s+", header=None)
    y_test = pd.read_csv(os.path.join(data_dir, "y_test.txt"), sep=r"\s+", header=None)[0]

    feat = pd.read_csv(os.path.join(data_dir, "features.txt"), sep=r"\s+", header=None)
    names = feat[1].tolist()
    # features.txt 里有重名，pandas 不允许列重名，加后缀区分
    seen, safe = {}, []
    for n in names:
        if n in seen:
            seen[n] += 1
            safe.append(f"{n}_{seen[n]}")
        else:
            seen[n] = 0
            safe.append(n)
    X_train.columns, X_test.columns = safe, safe
    print(f"训练 {X_train.shape[0]} 条 / 测试 {X_test.shape[0]} 条 / {X_train.shape[1]} 维特征")
    return X_train, y_train, X_test, y_test, safe


def fig_confusion(cm):
    """图 1：混淆矩阵。对角线越亮说明认得越准，非对角线是认错的地方。"""
    fig, ax = plt.subplots(figsize=(7.2, 5.8))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max())
    ax.set_xticks(range(6), LABELS, rotation=25, ha="right")
    ax.set_yticks(range(6), LABELS)
    ax.set_xlabel("模型判断", fontsize=10)
    ax.set_ylabel("实际动作", fontsize=10)
    ax.set_title("图1  6 类动作识别混淆矩阵（测试集）", fontsize=13, fontweight="bold", color=NAVY, pad=12)
    for i in range(6):
        for j in range(6):
            v = cm[i, j]
            ax.text(j, i, str(v), ha="center", va="center", fontsize=10,
                    color="white" if v > cm.max() * 0.55 else NAVY,
                    fontweight="bold" if i == j else "normal")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("样本数", fontsize=9)
    fig.text(0.99, 0.01, "数据：UCI HAR；21 人训练 / 9 人测试", ha="right", fontsize=8, color=GREY)
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    path = os.path.join(OUT, "fig1_confusion_matrix.png")
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return path


def fig_importance(model, names, order):
    """图 2：模型最依赖的 15 个特征。看看它是不是在用合理的信号做判断。"""
    imp = pd.Series(model.feature_importances_, index=names).sort_values(ascending=False)
    top = imp.head(15)[::-1]
    short = [n.replace("()", "").replace("-", " ") for n in top.index]
    fig, ax = plt.subplots(figsize=(7.6, 5.4))
    ax.barh(short, top.values, color=[TEAL if i % 2 == 0 else NAVY for i in range(len(top))])
    ax.set_xlabel("特征重要性（纯度下降）", fontsize=10)
    ax.set_title("图2  模型最看重的 15 个特征", fontsize=13, fontweight="bold", color=NAVY, pad=12)
    ax.tick_params(axis="y", labelsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.text(0.99, 0.01, "数据：UCI HAR；随机森林", ha="right", fontsize=8, color=GREY)
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    path = os.path.join(OUT, "fig2_feature_importance.png")
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return path


def main():
    data_dir = find_data_dir()
    X_train, y_train, X_test, y_test, names = load_data(data_dir)

    # 先跑一个"永远猜最多数那类"的基线，不然单看准确率不知道算高还是低
    base = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    base_acc = accuracy_score(y_test, base.predict(X_test))

    model = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    acc = accuracy_score(y_test, pred)
    macro_f1 = f1_score(y_test, pred, average="macro")
    cm = confusion_matrix(y_test, pred, labels=range(1, 7))

    paths = [fig_confusion(cm), fig_importance(model, names, None)]
    for p in paths:
        print("  ✔", os.path.relpath(p, BASE))

    report = classification_report(y_test, pred, labels=range(1, 7),
                                   target_names=LABELS, output_dict=True)
    rows = []
    for i, name in enumerate(LABELS, 1):
        r = report[name]
        rows.append({"活动": name, "精确率": round(r["precision"], 3),
                     "召回率": round(r["recall"], 3), "F1": round(r["f1-score"], 3),
                     "测试样本数": int(cm[i-1].sum())})
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "metrics.csv"), index=False, encoding="utf-8-sig")

    print("\n基线（只猜最多的一类）准确率：%.3f" % base_acc)
    print("随机森林准确率：%.4f" % acc)
    print("宏平均 F1：%.4f" % macro_f1)
    print("\n各类别表现：")
    for r in rows:
        print("  %-4s  P %.3f  R %.3f  F1 %.3f  n=%d" %
              (r["活动"], r["精确率"], r["召回率"], r["F1"], r["测试样本数"]))
    print("\n易混淆的三对：")
    pairs = []
    for i in range(6):
        for j in range(6):
            if i != j and cm[i, j] > 0:
                pairs.append((cm[i, j], LABELS[i], LABELS[j]))
    for n, a, b in sorted(pairs, reverse=True)[:3]:
        print("  实际%s 被认成%s：%d 次" % (a, b, n))
    print("\n完成。2 张图 + metrics.csv 已写到 output/。")


if __name__ == "__main__":
    main()

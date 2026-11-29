# -*- coding: utf-8 -*-
"""
UCI HAR 公开数据集的探索性分析。

30 名受试者，6 类活动（走路/上楼/下楼/坐着/站着/躺着），
手机加速度计和陀螺仪采集，561 维特征。
官方页面：https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones

数据不是我采集的，是 UCI 的公开数据集。第一次跑之前按 data/README.md
把 8 个 .txt 下载好放进 data/ 目录。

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
except ImportError as e:
    print("缺少依赖，请先运行：pip install -r ../requirements.txt")
    print("详细信息：", e)
    sys.exit(1)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data")
OUT = os.path.join(BASE, "output")
os.makedirs(OUT, exist_ok=True)
NAVY, TEAL, ORANGE, GREY = "#1F3A5F", "#2E7D7B", "#E07B39", "#8A97A6"

ACTIVITIES = {
    1: "走路 WALKING", 2: "上楼 WALKING_UP", 3: "下楼 WALKING_DOWN",
    4: "坐着 SITTING", 5: "站着 STANDING", 6: "躺着 LAYING",
}


def check_data():
    """确认 8 个数据文件都在。"""
    required = ["X_train.txt", "y_train.txt", "subject_train.txt",
                "X_test.txt", "y_test.txt", "subject_test.txt",
                "features.txt", "activity_labels.txt"]
    missing = [f for f in required if not os.path.exists(os.path.join(DATA, f))]
    if missing:
        print("数据文件缺失：", ", ".join(missing))
        print("请先按 data/README.md 的指引下载 UCI HAR 数据集，把所有 .txt 放进 project-b-uci-har/data/")
        sys.exit(1)


def load_and_merge():
    """读取 train/test 并合并，附上活动标签和受试者编号。"""
    def load_split(split):
        X = pd.read_csv(os.path.join(DATA, f"X_{split}.txt"), sep=r"\s+", header=None)
        y = pd.read_csv(os.path.join(DATA, f"y_{split}.txt"), sep=r"\s+", header=None)[0]
        subj = pd.read_csv(os.path.join(DATA, f"subject_{split}.txt"), sep=r"\s+", header=None)[0]
        df = X.copy()
        df["activity_id"] = y.values
        df["subject"] = subj.values
        df["split"] = split
        return df

    train, test = load_split("train"), load_split("test")
    df = pd.concat([train, test], ignore_index=True)
    # 读取 561 个特征名，作为列标签
    feat = pd.read_csv(os.path.join(DATA, "features.txt"), sep=r"\s+", header=None)
    feature_names = feat[1].tolist()
    # 前 561 列是特征，后面 3 列是我加的元数据列
    X_cols = df.columns[:len(feature_names)].tolist()
    rename_map = dict(zip(X_cols, feature_names))
    # 特征名可能重复，加后缀避免 pandas 报错
    seen, safe_map = {}, {}
    for old, new in rename_map.items():
        if new in seen:
            seen[new] += 1
            safe_map[old] = f"{new}_{seen[new]}"
        else:
            seen[new] = 0
            safe_map[old] = new
    df = df.rename(columns=safe_map)
    df["activity"] = df["activity_id"].map(ACTIVITIES)
    print(f"合并完成：{len(df)} 行 × {len(feature_names)} 特征；"
          f"训练 {len(train)} 行 / 测试 {len(test)} 行")
    return df, feature_names


def fig1_activity_distribution(df):
    """图 1：六类活动的样本量，先看数据均衡不均衡。"""
    counts = df["activity"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(counts.index, counts.values, color=[NAVY, TEAL, ORANGE, GREY, NAVY, TEAL])
    ax.set_ylabel("样本数")
    ax.set_title("图1  六类活动样本量分布", fontsize=13, fontweight="bold", color=NAVY)
    ax.tick_params(axis="x", rotation=20)
    for i, v in enumerate(counts.values):
        ax.text(i, v + 20, str(v), ha="center", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.text(0.99, 0.01, "数据：UCI HAR 公开数据集（30 名受试者）", ha="right", fontsize=8, color=GREY)
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    path = os.path.join(OUT, "fig1_activity_distribution.png")
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return path


def fig2_feature_by_activity(df):
    """图 2：tBodyAcc-mean()-X 在六类活动上的均值，看看这个特征有没有区分力。"""
    feat = "tBodyAcc-mean()-X"
    if feat not in df.columns:
        # 兼容不同版本数据集的列名差异
        candidates = [c for c in df.columns if "tBodyAcc-mean" in c]
        if not candidates:
            print(f"警告：找不到特征 {feat}，跳过图2")
            return None
        feat = candidates[0]
    grouped = df.groupby("activity")[feat].mean().sort_values()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(grouped.index, grouped.values, color=TEAL)
    ax.axvline(0, color=GREY, linewidth=0.8)
    ax.set_xlabel(f"{feat} 均值")
    ax.set_title("图2  同一特征在六类活动上的差异", fontsize=13, fontweight="bold", color=NAVY)
    ax.spines[["top", "right"]].set_visible(False)
    fig.text(0.99, 0.01, "数据：UCI HAR；选取加速度时域均值特征", ha="right", fontsize=8, color=GREY)
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    path = os.path.join(OUT, "fig2_feature_by_activity.png")
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return path


def fig3_subject_distribution(df):
    """图 3：每位受试者的样本量，看看是不是有人贡献特别多。"""
    counts = df.groupby("subject").size()
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.plot(counts.index, counts.values, marker="o", color=NAVY, linewidth=1.5, markersize=5)
    ax.axhline(counts.mean(), color=ORANGE, linestyle="--",
               label=f"均值 {counts.mean():.0f}")
    ax.set_xlabel("受试者编号")
    ax.set_ylabel("样本数")
    ax.set_title("图3  受试者数据量是否均衡", fontsize=13, fontweight="bold", color=NAVY)
    ax.legend(fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.text(0.99, 0.01, "数据：UCI HAR；30 名受试者", ha="right", fontsize=8, color=GREY)
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    path = os.path.join(OUT, "fig3_subject_distribution.png")
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return path


def main():
    check_data()
    df, feature_names = load_and_merge()
    print("生成图片：")
    paths = [fig1_activity_distribution(df), fig2_feature_by_activity(df), fig3_subject_distribution(df)]
    for p in paths:
        if p:
            print("  ✔", os.path.relpath(p, BASE))
    # 统计摘要
    summary = df.groupby("activity").agg(
        samples=("activity_id", "size"), subjects=("subject", "nunique")
    )
    summary.to_csv(os.path.join(OUT, "summary.csv"), encoding="utf-8-sig")
    print("  ✔ output/summary.csv")
    print("完成。3 张图已生成。")


if __name__ == "__main__":
    main()

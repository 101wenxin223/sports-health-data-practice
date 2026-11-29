# -*- coding: utf-8 -*-
"""
把两篇公众号文章里引用的数据整理成表格，再画三张图。

数据出处：
  文章1《测力台：把"看不见的力"变成可比较的证据》2026-11-06
    https://mp.weixin.qq.com/s/DUaBvKXoNtUZwEoeIgIf5A
  文章2《运动员的体态和跑姿，正在被"三维"看见》2026-11-10
    https://mp.weixin.qq.com/s/slVSQiMpCB-9K_zsGr6afQ
  逐条来源见 data/evidence.csv 的 source 列。数字都来自公开发表的文献和行业资料，
  不是我自己做的实验。

运行：python analysis.py
"""
import os
import sys

try:
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")  # 不弹窗口，直接存图片
    import matplotlib.pyplot as plt
except ImportError as e:
    print("缺少依赖，请先运行：pip install -r ../requirements.txt")
    print("详细信息：", e)
    sys.exit(1)

# 让图里的中文正常显示
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False  # 负号正常显示，比如 -14%

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data")
OUT = os.path.join(BASE, "output")
os.makedirs(OUT, exist_ok=True)

# 配色
NAVY, TEAL, ORANGE, GREY = "#1F3A5F", "#2E7D7B", "#E07B39", "#8A97A6"


def load_data():
    """第 1 步：读取数据。用 utf-8-sig 兼容 Excel 导出的 BOM 头。"""
    ev = pd.read_csv(os.path.join(DATA, "evidence.csv"), encoding="utf-8-sig")
    sym = pd.read_csv(os.path.join(DATA, "symmetry_qualitative.csv"), encoding="utf-8-sig")
    # 数据校验：关键列不能为空，否则后面画图会出错
    assert ev["value"].notna().all(), "evidence.csv 存在空值"
    assert sym["symmetry_level"].between(1, 3).all(), "对称性等级应在 1~3"
    return ev, sym


def pick(ev, metric):
    """小工具：按指标名取一行数据，便于下面按语义取数。"""
    row = ev.loc[ev["metric"] == metric]
    if row.empty:
        raise KeyError(f"evidence.csv 中找不到指标：{metric}")
    return row.iloc[0]


def fig1_sampling_rate(ev):
    """图 1：三套设备的采样率范围。文献给的是区间，所以画成区间条。"""
    devices = [
        ("测力台", "测力台采样率下限", "测力台采样率上限"),
        ("光学动作捕捉", "光学动作捕捉采样率下限", "光学动作捕捉采样率上限"),
        ("表面肌电 EMG", "表面肌电采样率下限", None),  # 文献写"≥1000"，上限未知
    ]
    names, lows, highs = [], [], []
    for name, lo_key, hi_key in devices:
        lo = float(pick(ev, lo_key)["value"])
        hi = float(pick(ev, hi_key)["value"]) if hi_key else lo * 2  # 开口区间用 2×下限示意
        names.append(name)
        lows.append(lo)
        highs.append(hi)

    fig, ax = plt.subplots(figsize=(8, 4.2))
    y = range(len(names))
    # 先画整段浅色底（区间），再画下限实色条，形成"范围"的视觉表达
    ax.barh(list(y), [h - l for l, h in zip(lows, highs)], left=lows,
            color=GREY, alpha=0.35, label="常见区间")
    ax.barh(list(y), lows, color=NAVY, label="下限")
    ax.set_yticks(list(y))
    ax.set_yticklabels(names, fontsize=11)
    ax.set_xlabel("采样率 (Hz)")
    ax.set_title("图1  三套采集设备的采样率不在一个量级", fontsize=13, fontweight="bold", color=NAVY)
    ax.legend(loc="lower right", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.text(0.99, 0.01, "数据：文章1（技术速递·测力台）｜区间为示意，肌电上限按 2×下限示意",
             ha="right", fontsize=8, color=GREY)
    fig.tight_layout()
    path = os.path.join(OUT, "fig1_sampling_rate.png")
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return path


def fig2_step_rate(ev):
    """图 2：步频 +10% → 髌股关节峰值受力 -14%。
    这是文章2引自 Lenhart 2014 的定量结论，用双面板呈现"干预"与"结果"。"""
    step_up = float(pick(ev, "步频提升幅度")["value"])          # 10
    force_down = float(pick(ev, "髌股关节峰值受力变化")["value"])  # -14

    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    # 左：步频干预
    axes[0].bar(["舒适步频", "提高后"], [100, 100 + step_up], color=[GREY, TEAL])
    axes[0].set_ylim(0, 125)
    axes[0].set_ylabel("相对值 (%)")
    axes[0].set_title(f"步频提高约 {step_up:.0f}%", fontsize=12, color=NAVY, fontweight="bold")
    for i, v in enumerate([100, 100 + step_up]):
        axes[0].text(i, v + 2, f"{v:.0f}%", ha="center", fontsize=10)
    # 右：受力结果
    axes[1].bar(["基线", "干预后"], [100, 100 + force_down], color=[GREY, ORANGE])
    axes[1].set_ylim(0, 125)
    axes[1].set_title(f"髌股关节峰值受力下降约 {abs(force_down):.0f}%", fontsize=12,
                      color=NAVY, fontweight="bold")
    for i, v in enumerate([100, 100 + force_down]):
        axes[1].text(i, v + 2, f"{v:.0f}%", ha="center", fontsize=10)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("图2  一个可量化、可追踪的训练变量", fontsize=13, fontweight="bold", color=NAVY)
    fig.text(0.99, 0.01, "数据：Lenhart 2014 (MSSE)，转引自文章2；示意性对比，非特定运动员实测",
             ha="right", fontsize=8, color=GREY)
    fig.tight_layout(rect=[0, 0.03, 1, 0.93])
    path = os.path.join(OUT, "fig2_step_rate.png")
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return path


def fig3_symmetry(sym):
    """图 3：对称性排序。原文只有排序没有数值，所以画等级条，不填百分比。"""
    sym = sym.sort_values("symmetry_level")
    fig, ax = plt.subplots(figsize=(8, 3.6))
    colors = [ORANGE, TEAL, NAVY]
    ax.barh(sym["modality"], sym["symmetry_level"], color=colors, height=0.55)
    ax.set_xlim(0, 3.6)
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(["最低", "中等", "最高"])
    ax.set_xlabel("对称性等级（定性排序）")
    for i, (_, row) in enumerate(sym.iterrows()):
        ax.text(row["symmetry_level"] + 0.06, i, row["note"], va="center", fontsize=10)
    ax.set_title("图3  “看着对称”不等于“发力对称”", fontsize=13, fontweight="bold", color=NAVY)
    ax.spines[["top", "right"]].set_visible(False)
    fig.text(0.99, 0.01, "数据：McAllister & Costigan 2019，转引自文章1；原文为定性排序，未给具体数值",
             ha="right", fontsize=8, color=GREY)
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    path = os.path.join(OUT, "fig3_symmetry.png")
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return path


def main():
    ev, sym = load_data()
    print(f"读取数据：evidence.csv {len(ev)} 条，symmetry_qualitative.csv {len(sym)} 条")
    paths = [fig1_sampling_rate(ev), fig2_step_rate(ev), fig3_symmetry(sym)]
    # 统计摘要
    summary = ev.groupby("category")["value"].agg(["count", "mean", "min", "max"]).round(2)
    summary.to_csv(os.path.join(OUT, "summary.csv"), encoding="utf-8-sig")
    print("生成图片：")
    for p in paths:
        print("  ✔", os.path.relpath(p, BASE))
    print("  ✔ output/summary.csv")
    print("完成。3 张图已生成。")


if __name__ == "__main__":
    main()

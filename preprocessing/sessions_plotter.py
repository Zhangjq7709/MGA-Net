
# !/usr/bin/env python
"""
sessions_plotter.py has 3 functions to create spectogram, histogram, 2d_histogram from [(ts, size),..] session.
"""

import matplotlib.pyplot as plt
import numpy as np
import os

MTU = 1500


def session_spectogram(ts, sizes, name=None):
    # 绘制散点图
    plt.scatter(ts, sizes, marker='.')
    # 设置y轴范围
    plt.ylim(0, MTU)
    # 设置x轴范围
    plt.xlim(ts[0], ts[-1])
    # 设置y轴刻度
    # plt.yticks(np.arange(0, MTU, 10))
    # 设置x轴刻度
    # plt.xticks(np.arange(int(ts[0]), int(ts[-1]), 10))
    # 设置标题
    plt.title(name + " Session Spectogram")
    # 设置y轴标签
    plt.ylabel('Size [B]')
    # 设置x轴标签
    plt.xlabel('Time [sec]')

    # 显示网格
    plt.grid(True)
    # 显示图形
    plt.show()


def session_atricle_spectogram(ts, sizes, fpath=None, show=True, tps=None):
    # 如果没有指定tps，则计算最大时间差
    if tps is None:
        max_delta_time = ts[-1] - ts[0]
    else:
        max_delta_time = tps

    # 将时间戳归一化
    ts_norm = ((np.array(ts) - ts[0]) / max_delta_time) * MTU
    plt.figure()
    # 绘制散点图
    plt.scatter(ts_norm, sizes, marker=',', c='k', s=5)
    # 设置y轴范围
    plt.ylim(0, MTU)
    # 设置x轴范围
    plt.xlim(0, MTU)
    # 设置y轴标签
    plt.ylabel('Packet Size [B]')
    # 设置x轴标签
    plt.xlabel('Normalized Arrival Time')
    # 设置颜色映射
    plt.set_cmap('binary')
    # 设置坐标轴比例相等
    plt.axes().set_aspect('equal')
    # 关闭网格
    plt.grid(False)
    # 如果指定了保存路径，则保存图片
    if fpath is not None:
        # plt.savefig(OUTPUT_DIR + fname, bbox_inches='tight', pad_inches=1)
        plt.savefig(fpath, bbox_inches='tight')
    # 如果指定了显示，则显示图片
    if show:
        plt.show()
    # 关闭图片
    plt.close()


def session_histogram(sizes, plot=False):
    # 计算sizes中每个元素在0到MTU之间的直方图
    hist, bin_edges = np.histogram(sizes, bins=range(0, MTU + 1, 1))
    # 如果plot为True，则绘制直方图
    if plot:
        plt.bar(bin_edges[:-1], hist, width=1)
        # 设置x轴的范围
        plt.xlim(min(bin_edges), max(bin_edges) + 100)
        # 显示直方图
        plt.show()
    # 返回直方图，类型为np.uint16
    return hist.astype(np.uint16)


def sessions_2ch_histogram(ts1, sizes1, ts2, sizes2, plot=False, save_path=None, tps=None, bins=MTU):
    if ts1.size == 0:
        ts1 = np.array([0.0])
        sizes1 = np.array([0])
    if ts2.size == 0:
        ts2 = np.array([0.0])
        sizes2 = np.array([0])

    # 计算最大时间差
    if tps is None:
        max_delta_time_1 = ts1[-1] - ts1[0]
        max_delta_time_2 = ts2[-1] - ts2[0]
        max_delta_time = max(max_delta_time_1, max_delta_time_2)
    else:
        max_delta_time = tps
    # print("max_delta_time:", max_delta_time)

    # 时间戳归一化
    ts_norm1 = ((np.array(ts1) - ts1[0]) / max_delta_time) * MTU
    ts_norm2 = ((np.array(ts2) - ts2[0]) / max_delta_time) * MTU
    H_in, _, _ = np.histogram2d(ts_norm1, sizes1, bins=(range(0, MTU + 1, 1), range(0, MTU + 1, 1)))
    H_out, _, _ = np.histogram2d(ts_norm2, sizes2, bins=(range(0, MTU + 1, 1), range(0, MTU + 1, 1)))

    # 堆叠成双通道: (2, 1500, 1500)
    H_2ch = np.stack([H_in, H_out], axis=0).astype(np.uint16)
    # print("ts_norm1:", ts_norm1)
    # print("ts_norm2:", ts_norm2)
    # 计算两个通道的二维直方图
    fig, axs = plt.subplots(1, 2, figsize=(12, 5))

    axs[0].scatter(ts_norm1, sizes1, s=5, c='blue', marker='.')
    axs[0].set_title("Inbound")
    axs[0].set_xlabel("Normalized Time")
    axs[0].set_ylabel("Packet Size [B]")
    axs[0].set_xlim(0, MTU)
    axs[0].set_ylim(0, MTU)

    axs[1].scatter(ts_norm2, sizes2, s=5, c='red', marker='.')
    axs[1].set_title("Outbound")
    axs[1].set_xlabel("Normalized Time")
    axs[1].set_ylabel("Packet Size [B]")
    axs[1].set_xlim(0, MTU)
    axs[1].set_ylim(0, MTU)

    plt.tight_layout()

    # 是否绘图

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=200)
        plt.close(fig)
    elif plot:
        plt.show()

    plt.close(fig)
    return H_2ch
#!/usr/bin/env python
"""
Read traffic_csv
"""
from __future__ import annotations

import os
import argparse
import csv
import sys
from sessions_plotter import *
import glob
import re
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from extract_payload_1 import pcap_to_array, reset_gray_image_counters
import matplotlib
matplotlib.use('Agg')   # 强制使用无界面后端
from types import SimpleNamespace

FLAGS = None
# INPUT = "../data/Obfuscated_Mining/raw_pcaps/cromine/crymine.csv"
# INPUT_DIR = "../data/Obfuscated_Mining/datasets"
# CLASSES_DIR = "../data/Obfuscated_Mining/datasets"
# INPUT = "../../data/flowpic/mine.raw.csv"
# INPUT_DIR = "../../data/flowpic"
# CLASSES_DIR = "../../data/flowpic"
INPUT = "/mnt/proj/new_project/data/non-vpn/split_dataset/csv/train/browsing_train.csv"
# INPUT = "../data/vpn/split/email_train.csv"

INPUT_DIR = "../data/tcm/"
# CLASSES_DIR = "../data/non-vpn/split_dataset/class0"
CLASSES_DIR = "/mnt/proj/new_project/data/hyper_sweep_nonvpn/p5_b169/train/"

#pcap_dir = "/mnt/data/flowpic8233/zhangjiaqi_flowpics_vs_doublechannel_test/test1/browsing/non-vpn/"  # PCAP 文件所在目录
# pcap_dir ="/mnt/data/flowpic8233/zhangjiaqi_flowpics_vs_doublechannel_test/test1/email/vpn/"
# pcap_dir ="/mnt/data/flowpic8233/zhangjiaqi_flowpics_vs_doublechannel_test/test1/non-vpn/Voip/"
pcap_dir ="/mnt/data/flowpic8233/zhangjiaqi_flowpics_vs_doublechannel_test/test1/non-vpn/browsing"
# pcap_dir ="/mnt/data/flowpic8233/zhangjiaqi_flowpics_vs_doublechannel_test/test1/tor/browsing/"



output_dir = "/mnt/proj/new_project/data/hyper_sweep_nonvpn/p5_b169/train/"  # 输出图像的目录
# LABEL_IND = 1
TPS = 60 # 时间每会话（秒）
DELTA_T = 5 # D分开会话之间的Delta T
MIN_WINDOW_TIME = 0    #一个会话片段最小要有 50 秒的数据才会被保留；
MIN_PACKETS_PER_DIRECTION = 10  # 每个窗口入/出方向最小包数

# 点击运行默认配置（无命令行参数时自动使用）
# 单 CSV 模式：设 input_root 为 None；多类模式：设 input_root 为 csv 根目录（其下含 train/class0 等）
DEFAULT_AUTO_RUN = {
    "input": "/mnt/proj/new_project/data/non-vpn/split_dataset/csv/train/browsing_train.csv",
    "input_root": None,  # 例: "/path/csv" -> /path/csv/train/class0/*.csv
    "num_classes": 5,
    "splits": "train,test",
    "pcap_dirs": None,  # 例: "path0,path1,path2,path3,path4" 与 class0..4 对齐；None 则每类都用 pcap_dir
    "pcap_dir": "/mnt/data/flowpic8233/zhangjiaqi_flowpics_vs_doublechannel_test/test1/non-vpn/browsing",
    "out_root": "/mnt/proj/new_project/data/hyper_sweep_nonvpn",
    "split_name": "train",
    "sweep_packet_nums": "5",
    "sweep_byte_nums": "169,256,324,400,512,1024,1280",
    "target_size": 1000,
    "train_target_size": None,  # None 表示用 target_size
    "test_target_size": None,
    "batch_size": 1000,
    "min_packets": MIN_PACKETS_PER_DIRECTION,
    # None 表示跟随 packet sweep 值
    "flow_packet_num_in": None,
    "flow_packet_num_out": None,
    "keep_header": True,
    "keep_payload": True,
}


"""将处理好的 dataset 保存为 chat.npy 文件。"""
def export_dataset(dataset):
    print("Start export dataset")
    np.save(os.path.join(CLASSES_DIR, "matrices.npy"), dataset)

    print(dataset.shape)
def makedir(new_dir):
    if not os.path.exists(new_dir):
        os.makedirs(new_dir)

"""为每个 class（例如 chat/vpn、browsing/reg）单独保存一个 chat.npy 文件。"""
def export_class_dataset(dataset, class_dir,file_path):
    print("Start export dataset")
    os.makedirs(class_dir, exist_ok=True)  # 确保目标目录存在

    # 根据输入文件名自动生成保存名，例如 Up_normal_mine1.csv -> Up_normal_mine1.npy
    base_name = os.path.splitext(os.path.basename(file_path))[0]
    save_path = os.path.join(class_dir, base_name + "chat.npy")
    #print(dataset.shape)

#从 chat.npy 文件中载入预处理后的 dataset。
def import_dataset():
    # 导入数据集
    print("Import dataset")
    # 加载数据集
    dataset = np.load(os.path.splitext(INPUT)[0] + "chat.npy")
    # 打印数据集形状
    print(dataset.shape)
    # 返回数据集
    return dataset

def traffic_csv_converter(
    file_path,
    save_dir=None,
    target_size=None,
    augment_func=None,
    batch_size=1000,
    min_packets_per_direction=MIN_PACKETS_PER_DIRECTION,
    pcap_dir_override=None,
    output_dir_override=None,
    flow_packet_num_in=5,
    flow_packet_num_out=5,
    byte_num=None,
    keep_header=True,
    keep_payload=True,
):
    """
    将 CSV 转为 2D 流量直方图，并保证 dataset 至少 target_size。
    每累计1000个样本保存一次。
    """
    _pcap_dir = pcap_dir if pcap_dir_override is None else pcap_dir_override
    _output_dir = output_dir if output_dir_override is None else output_dir_override
    os.makedirs(_output_dir, exist_ok=True)
    # 与 extract_payload 全局计数器解耦：否则连续跑多类/多 sweep 时 batch_1/2/3 会错位或堆在同一 class 下
    reset_gray_image_counters()
    print("Running on " + file_path)

    batch_idx = 1
    batch_list = []   # 批次缓冲区

    counter = 0
    flows_direction = {"inbound": [], "outbound": []}
    executor = ThreadPoolExecutor(max_workers=2)

    with open(file_path, 'r') as csv_file:
        reader = csv.reader(csv_file)
        for i, row in enumerate(reader):
            session_tuple_key = tuple(row[:9])
            direction = row[6]
            start_time = float(row[7])
            length = int(row[8])
            ts = np.array(row[9:9 + length], dtype=float)
            sizes = np.array(row[9 + length:], dtype=int)

            if direction == "outbound":
                flows_direction["outbound"].append((sizes, ts))
            else:
                flows_direction["inbound"].append((sizes, ts))

            while flows_direction["inbound"] and flows_direction["outbound"]:

                sizes_in, ts_in = flows_direction["inbound"].pop(0)
                sizes_out, ts_out = flows_direction["outbound"].pop(0)
                max_time = max(ts_in[-1], ts_out[-1])

                for t in range(max(1, int(max_time / DELTA_T - TPS / DELTA_T) + 1)):
                    mask_in = (ts_in >= t * DELTA_T) & (ts_in <= t * DELTA_T + TPS)
                    mask_out = (ts_out >= t * DELTA_T) & (ts_out <= t * DELTA_T + TPS)

                    ts_in_mask, sizes_in_mask = ts_in[mask_in], sizes_in[mask_in]
                    ts_out_mask, sizes_out_mask = ts_out[mask_out], sizes_out[mask_out]

                    # 过滤过稀窗口：保证双向最小包数，降低全黑图概率
                    if min(len(ts_in_mask), len(ts_out_mask)) < min_packets_per_direction:
                        continue

                    window_time = max(ts_in_mask[-1] - ts_in_mask[0] if len(ts_in_mask) > 0 else 0,
                                      ts_out_mask[-1] - ts_out_mask[0] if len(ts_out_mask) > 0 else 0)
                    if window_time >= MIN_WINDOW_TIME:

                        # 原逻辑保留
                        future_pcap = executor.submit(
                            pcap_to_array,
                            t, session_tuple_key, _pcap_dir, _output_dir,
                            (DELTA_T * t), (DELTA_T * t) + TPS,
                            if_augment=False,
                            flow_packet_num_in=flow_packet_num_in,
                            flow_packet_num_out=flow_packet_num_out,
                            byte_num=byte_num,
                            keep_header=keep_header,
                            keep_payload=keep_payload,
                        )

                        future_hist = executor.submit(
                            sessions_2ch_histogram,
                            ts_in_mask, sizes_in_mask,
                            ts_out_mask, sizes_out_mask
                        )

                        _ = future_pcap.result()
                        h = future_hist.result()

                        batch_list.append(h)
                        counter += 1
                        print(f"Processed {counter} windows")
                        if len(batch_list) >= batch_size:
                            save_path = os.path.join(
                                os.path.dirname(_output_dir),
                                f"matrices_{batch_idx}.npy"
                            )
                            np.save(save_path, np.asarray(batch_list, dtype=np.uint16))
                            print(f"[+] Saved {save_path} with {len(batch_list)} samples")
                            batch_idx += 1
                            batch_list = []

                        if counter == target_size:
                            if batch_list:
                                save_path = os.path.join(
                                    os.path.dirname(_output_dir),
                                    f"matrices_{batch_idx}.npy"
                                )
                                np.save(save_path, np.asarray(batch_list, dtype=np.uint16))
                                print(f"[+] Final saved {save_path} with {len(batch_list)} samples")
                                batch_list = []

                            executor.shutdown(wait=True)
                            print(
                                f"[done] reached target_size={target_size} for {_output_dir}"
                            )
                            return counter
    if batch_list:
        save_path = os.path.join(
            os.path.dirname(_output_dir),
            f"matrices_{batch_idx}.npy"
        )
        np.save(save_path, np.asarray(batch_list, dtype=np.uint16))
        print(f"[+] Final saved {save_path} with {len(batch_list)} samples")
        batch_list = []
    executor.shutdown(wait=True)
    if target_size is not None and counter < target_size:
        print(
            f"[warn] CSV exhausted before target_size: generated {counter}/{target_size} "
            f"-> {_output_dir}\n"
            f"       (双向流+滑动窗口+min_packets/window_time 过滤后可用窗口不足)"
        )
    else:
        print(f"[done] generated {counter} samples -> {_output_dir}")
    return counter
    # #                     # ---- 达到1000，立刻保存 ----
    #                     if len(batch_list) >= batch_size:
    #                         save_path = os.path.join(
    #                             CLASSES_DIR, f"matrices_{batch_idx}.npy"
    #                         )
    #                         np.save(save_path, np.array(batch_list))
    #                         print(f"[+] Saved {save_path} with {len(batch_list)} samples!")
    #                         batch_idx += 1
    #                         batch_list = []  # 清空，开始下一批
    #
    #                     # # ----- 达到 target_size 即退出 ----
    #                     if target_size and counter >= target_size:
    #                         executor.shutdown(wait=True)
    #                         # 最后剩余样本另存
    #                         if len(batch_list) > 0:
    #                             save_path = os.path.join(
    #                                 CLASSES_DIR, f"matrices_{batch_idx}.npy"
    #                             )
    #                             np.save(save_path, np.array(batch_list))
    #                             print(
    #                                 f"[+] Final saved {save_path} with {len(batch_list)} samples!"
    #                             )
    #                         print(f"Reached target size {target_size}.")
    #                         return None
    #
    # executor.shutdown(wait=True)
    #
    # # 全部处理完，还有剩余不足1000的
    # if len(batch_list) > 0:
    #     save_path = os.path.join(CLASSES_DIR, f"matrices_{batch_idx}.npy")
    #     np.save(save_path, np.array(batch_list))
    #     print(f"[+] Final saved {save_path} with {len(batch_list)} samples!")
    #
    # print("[✓] Done.")
    # return None


def _parse_csv_splits(s):
    return [x.strip() for x in s.split(",") if x.strip()]


def _parse_pcap_dirs(s):
    if not s:
        return []
    return [x.strip() for x in s.split(",") if x.strip()]


def discover_class_jobs(input_root, split_name, num_classes):
    """
    在 input_root/{split}/class{k}/ 下找 *.csv（多个时取字典序第一个）。
    返回 [(class_id, csv_path), ...]，与训练侧 root/{split}/class{k}/gray_images 一致。
    """
    jobs = []
    for cid in range(num_classes):
        class_dir = os.path.join(input_root, split_name, f"class{cid}")
        if not os.path.isdir(class_dir):
            print(f"[multi] skip: missing {class_dir}")
            continue
        csvs = sorted(glob.glob(os.path.join(class_dir, "*.csv")))
        if not csvs:
            print(f"[multi] skip: no *.csv under {class_dir}")
            continue
        if len(csvs) > 1:
            print(f"[multi] warn: multiple csv in {class_dir}, using {os.path.basename(csvs[0])}")
        jobs.append((cid, csvs[0]))
    return jobs


def resolve_pcap_dir_for_class(class_id, pcap_dirs_list, fallback_pcap_dir):
    if not pcap_dirs_list:
        return fallback_pcap_dir
    if len(pcap_dirs_list) == 1:
        return pcap_dirs_list[0]
    if class_id < len(pcap_dirs_list):
        return pcap_dirs_list[class_id]
    print(
        f"[multi] warn: class{class_id} has no pcap_dirs entry (len={len(pcap_dirs_list)}), "
        f"using last: {pcap_dirs_list[-1]}"
    )
    return pcap_dirs_list[-1]


def run_sweep_single_input(flags, keep_header, keep_payload, p_list, b_list):
    """原逻辑：单个 CSV + 单个 split 名。"""
    for p in p_list:
        for b in b_list:
            tag = f"p{p}_b{b}"
            combo_out = os.path.join(flags.out_root, tag, flags.split_name, "gray_images")
            print("\n" + "=" * 70)
            print(f"[SWEEP] csv={os.path.basename(flags.input)} packet={p} byte={b} -> {combo_out}")
            print("=" * 70)
            _in = flags.flow_packet_num_in if flags.flow_packet_num_in is not None else p
            _out = flags.flow_packet_num_out if flags.flow_packet_num_out is not None else p
            traffic_csv_converter(
                flags.input,
                save_dir=None,
                target_size=flags.target_size,
                batch_size=flags.batch_size,
                min_packets_per_direction=flags.min_packets,
                pcap_dir_override=flags.pcap_dir,
                output_dir_override=combo_out,
                flow_packet_num_in=_in,
                flow_packet_num_out=_out,
                byte_num=b,
                keep_header=keep_header,
                keep_payload=keep_payload,
            )


def run_sweep_multi_class(flags, keep_header, keep_payload, p_list, b_list):
    """
    多类：input_root/{split}/class{k}/*.csv -> out_root/p{p}_b{b}/{split}/class{k}/gray_images
    """
    splits = _parse_csv_splits(flags.splits)
    if not splits:
        raise SystemExit("[multi] --splits is empty")

    pcap_list = _parse_pcap_dirs(flags.pcap_dirs)
    # CipherSpectrum and other staged datasets may provide
    # pcap_dir/class0, pcap_dir/class1, ... directly.  Auto-discover these
    # folders instead of silently sending every class to one directory.
    if not pcap_list and flags.pcap_dir and os.path.isdir(flags.pcap_dir):
        candidates = [os.path.join(flags.pcap_dir, f"class{cid}")
                      for cid in range(flags.num_classes)]
        if all(os.path.isdir(d) for d in candidates):
            # Keep this as a list.  resolve_pcap_dir_for_class indexes by
            # class id; storing a comma-joined string would index characters
            # (e.g. class28 -> 'p') instead of directories.
            pcap_list = candidates
    if not pcap_list and not flags.pcap_dir:
        raise SystemExit("[multi] need --pcap_dir and/or --pcap_dirs")

    if pcap_list and len(pcap_list) == 1 and flags.num_classes > 1:
        print("[multi] note: single entry in --pcap_dirs -> all classes use that directory")

    train_ts = flags.train_target_size if flags.train_target_size is not None else flags.target_size
    test_ts = flags.test_target_size if flags.test_target_size is not None else flags.target_size

    for p in p_list:
        for b in b_list:
            tag = f"p{p}_b{b}"
            _in = flags.flow_packet_num_in if flags.flow_packet_num_in is not None else p
            _out = flags.flow_packet_num_out if flags.flow_packet_num_out is not None else p

            for split_name in splits:
                ts = train_ts if split_name == "train" else test_ts
                jobs = discover_class_jobs(flags.input_root, split_name, flags.num_classes)
                if not jobs:
                    print(f"[multi] no jobs for split={split_name}, skip")
                    continue

                for class_id, csv_path in jobs:
                    combo_out = os.path.join(
                        flags.out_root, tag, split_name, f"class{class_id}", "gray_images"
                    )
                    pdir = resolve_pcap_dir_for_class(class_id, pcap_list, flags.pcap_dir)
                    print("\n" + "=" * 70)
                    print(
                        f"[MULTI] split={split_name} class={class_id} "
                        f"packet={p} byte={b}\n"
                        f"        csv={csv_path}\n"
                        f"        pcap_dir={pdir}\n"
                        f"        -> {combo_out}"
                    )
                    print("=" * 70)
                    traffic_csv_converter(
                        csv_path,
                        save_dir=None,
                        target_size=ts,
                        batch_size=flags.batch_size,
                        min_packets_per_direction=flags.min_packets,
                        pcap_dir_override=pdir,
                        output_dir_override=combo_out,
                        flow_packet_num_in=_in,
                        flow_packet_num_out=_out,
                        byte_num=b,
                        keep_header=keep_header,
                        keep_payload=keep_payload,
                    )


def run_vpn_tor_header_payload_suite(flags):
    """
    顺序生成四套数据集：
      - VPN (4-class): payload-only / header-only
      - Tor (5-class): payload-only / header-only

    目录结构要求（多类模式）：
      input_root/{train,test}/class{k}/*.csv
    输出结构：
      out_root/{vpn_payload_only|vpn_header_only|tor_payload_only|tor_header_only}/p{p}_b{b}/{split}/class{k}/gray_images
    """
    p_list = _parse_int_list(flags.sweep_packet_nums)
    b_list = _parse_int_list(flags.sweep_byte_nums)

    common = {
        "splits": flags.splits,
        "target_size": flags.target_size,
        "train_target_size": flags.train_target_size,
        "test_target_size": flags.test_target_size,
        "batch_size": flags.batch_size,
        "min_packets": flags.min_packets,
        "flow_packet_num_in": flags.flow_packet_num_in,
        "flow_packet_num_out": flags.flow_packet_num_out,
    }

    def _auto_pcap_dirs(pcap_root: str, num_classes: int) -> str | None:
        """
        If pcap_root contains per-class subfolders (class0/class1/...), build a pcap_dirs string.
        Otherwise return None and caller should fall back to single pcap_dir.
        """
        if not pcap_root:
            return None
        if not os.path.isdir(pcap_root):
            return None
        candidates = []
        ok = True
        for cid in range(num_classes):
            d = os.path.join(pcap_root, f"class{cid}")
            if not os.path.isdir(d):
                ok = False
                break
            candidates.append(d)
        if ok and candidates:
            return ",".join(candidates)
        return None

    jobs = [
        {
            "name": "vpn",
            "input_root": flags.vpn_input_root,
            "num_classes": 4,
            # Prefer explicit per-class pcap dirs; else auto-detect class subfolders under pcap_dir; else use single pcap_dir.
            "pcap_dirs": getattr(flags, "vpn_pcap_dirs", None),
            "pcap_dir": flags.vpn_pcap_dir,
        },
        {
            "name": "tor",
            "input_root": flags.tor_input_root,
            "num_classes": 5,
            "pcap_dirs": getattr(flags, "tor_pcap_dirs", None),
            "pcap_dir": flags.tor_pcap_dir,
        },
    ]

    modes = [
        ("payload_only", False, True),  # keep_header, keep_payload
        ("header_only", True, False),
    ]

    for j in jobs:
        if not j["input_root"] or (not j.get("pcap_dirs") and not j.get("pcap_dir")):
            raise SystemExit(
                f"[suite] missing paths for {j['name']}: "
                f"input_root={j['input_root']} pcap_dir={j.get('pcap_dir')} pcap_dirs={j.get('pcap_dirs')}"
            )

        for suffix, keep_header, keep_payload in modes:
            out_root = os.path.join(flags.out_root, f"{j['name']}_{suffix}")

            # Derive pcap_dirs if user passed a root that contains class subfolders.
            pcap_dirs = j.get("pcap_dirs")
            pcap_dir = j.get("pcap_dir")
            if not pcap_dirs and pcap_dir:
                pcap_dirs = _auto_pcap_dirs(pcap_dir, j["num_classes"])

            ns = SimpleNamespace(
                **common,
                input_root=j["input_root"],
                num_classes=j["num_classes"],
                pcap_dirs=pcap_dirs,
                pcap_dir=pcap_dir,
                out_root=out_root,
            )
            print("\n" + "=" * 90)
            print(
                f"[SUITE] dataset={j['name']} classes={j['num_classes']} mode={suffix}\n"
                f"        input_root={j['input_root']}\n"
                f"        pcap_dir={pcap_dir}\n"
                f"        pcap_dirs={'<auto>' if (pcap_dirs and pcap_dir and pcap_dirs == _auto_pcap_dirs(pcap_dir, j['num_classes'])) else pcap_dirs}\n"
                f"        out_root={out_root}\n"
                f"        keep_header={keep_header} keep_payload={keep_payload}\n"
                f"        packets={flags.sweep_packet_nums} bytes={flags.sweep_byte_nums}"
            )
            print("=" * 90)
            run_sweep_multi_class(ns, keep_header, keep_payload, p_list, b_list)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="灰度图 sweep：单 CSV 或 input_root 多类（class0.. 与 data_process 目录一致）"
    )
    parser.add_argument('--input', type=str, default=INPUT, help='单文件模式：CSV 路径')
    parser.add_argument(
        '--input_root',
        type=str,
        default=None,
        help='多类模式：CSV 根目录，其下为 {split}/class{k}/*.csv，例如 .../csv',
    )
    parser.add_argument('--num_classes', type=int, default=5, help='多类模式：类别数 class0..class{n-1}')
    parser.add_argument(
        '--splits',
        type=str,
        default="train,test",
        help='多类模式：逗号分隔，如 train,test',
    )
    parser.add_argument(
        '--pcap_dirs',
        type=str,
        default=None,
        help='多类推荐：与 class 顺序一致的 PCAP 根目录列表，逗号分隔；仅一项则所有类共用',
    )
    parser.add_argument('--target_size', type=int, default=1000, help='每任务最多样本（单类模式；多类时作默认）')
    parser.add_argument(
        '--train_target_size',
        type=int,
        default=None,
        help='多类：train split 每类上限，默认等于 --target_size',
    )
    parser.add_argument(
        '--test_target_size',
        type=int,
        default=None,
        help='多类：test split 每类上限，默认等于 --target_size',
    )
    parser.add_argument('--batch_size', type=int, default=1000, help='保留参数（当前灰度图逻辑未用 npy 分批）')
    parser.add_argument('--min_packets', type=int, default=MIN_PACKETS_PER_DIRECTION, help='窗口入/出方向最小包数')
    parser.add_argument('--pcap_dir', type=str, default=pcap_dir, help='PCAP 目录（单类模式；多类作 fallback）')
    parser.add_argument('--out_root', type=str, default="/mnt/proj/new_project/data/hyper_sweep_nonvpn", help='输出根目录')
    parser.add_argument('--sweep_packet_nums', type=str, default="5", help='逗号分隔，例如 5,10,16')
    parser.add_argument('--sweep_byte_nums', type=str, default="169", help='逗号分隔，例如 169,256,324')
    parser.add_argument('--split_name', type=str, default="train", help='单文件模式：输出子目录名 train/test')
    parser.add_argument('--flow_packet_num_in', type=int, default=None, help='可选：固定输入流包数（优先级高于 sweep packet）')
    parser.add_argument('--flow_packet_num_out', type=int, default=None, help='可选：固定输出流包数（优先级高于 sweep packet）')
    parser.add_argument('--keep_header', action='store_true', help='保留包头信息')
    parser.add_argument('--keep_payload', action='store_true', help='保留负载信息')
    parser.add_argument(
        "--run_vpn_tor_hp",
        action="store_true",
        help="顺序生成 VPN(4类) / Tor(5类) 的 payload-only 与 header-only 数据集",
    )
    parser.add_argument("--vpn_input_root", type=str, default=None, help="VPN CSV 根目录（含 train/test/class*）")
    parser.add_argument("--tor_input_root", type=str, default=None, help="Tor CSV 根目录（含 train/test/class*）")
    parser.add_argument(
        "--vpn_pcap_dir",
        type=str,
        default=None,
        help="VPN PCAP 根目录；可直接是包含 class0.. 子目录的目录",
    )
    parser.add_argument(
        "--tor_pcap_dir",
        type=str,
        default=None,
        help="Tor PCAP 根目录；可直接是包含 class0.. 子目录的目录",
    )
    parser.add_argument(
        "--vpn_pcap_dirs",
        type=str,
        default=None,
        help="可选：VPN 每类 PCAP 目录列表（逗号分隔，与 class0.. 对齐）；优先级高于 --vpn_pcap_dir",
    )
    parser.add_argument(
        "--tor_pcap_dirs",
        type=str,
        default=None,
        help="可选：Tor 每类 PCAP 目录列表（逗号分隔，与 class0.. 对齐）；优先级高于 --tor_pcap_dir",
    )
    if len(sys.argv) == 1:
        auto_args = [
            "--input", str(DEFAULT_AUTO_RUN["input"]),
            "--pcap_dir", str(DEFAULT_AUTO_RUN["pcap_dir"]),
            "--out_root", str(DEFAULT_AUTO_RUN["out_root"]),
            "--split_name", str(DEFAULT_AUTO_RUN["split_name"]),
            "--sweep_packet_nums", str(DEFAULT_AUTO_RUN["sweep_packet_nums"]),
            "--sweep_byte_nums", str(DEFAULT_AUTO_RUN["sweep_byte_nums"]),
            "--target_size", str(DEFAULT_AUTO_RUN["target_size"]),
            "--batch_size", str(DEFAULT_AUTO_RUN["batch_size"]),
            "--min_packets", str(DEFAULT_AUTO_RUN["min_packets"]),
        ]
        if DEFAULT_AUTO_RUN.get("input_root"):
            auto_args += ["--input_root", str(DEFAULT_AUTO_RUN["input_root"])]
            auto_args += ["--num_classes", str(DEFAULT_AUTO_RUN.get("num_classes", 5))]
            auto_args += ["--splits", str(DEFAULT_AUTO_RUN.get("splits", "train,test"))]
            if DEFAULT_AUTO_RUN.get("pcap_dirs"):
                auto_args += ["--pcap_dirs", str(DEFAULT_AUTO_RUN["pcap_dirs"])]
            if DEFAULT_AUTO_RUN.get("train_target_size") is not None:
                auto_args += ["--train_target_size", str(DEFAULT_AUTO_RUN["train_target_size"])]
            if DEFAULT_AUTO_RUN.get("test_target_size") is not None:
                auto_args += ["--test_target_size", str(DEFAULT_AUTO_RUN["test_target_size"])]
        if DEFAULT_AUTO_RUN["flow_packet_num_in"] is not None:
            auto_args += ["--flow_packet_num_in", str(DEFAULT_AUTO_RUN["flow_packet_num_in"])]
        if DEFAULT_AUTO_RUN["flow_packet_num_out"] is not None:
            auto_args += ["--flow_packet_num_out", str(DEFAULT_AUTO_RUN["flow_packet_num_out"])]
        if DEFAULT_AUTO_RUN["keep_header"]:
            auto_args += ["--keep_header"]
        if DEFAULT_AUTO_RUN["keep_payload"]:
            auto_args += ["--keep_payload"]
        print("[AUTO-RUN] no CLI args detected, using DEFAULT_AUTO_RUN config")
        FLAGS = parser.parse_args(auto_args)
    else:
        FLAGS = parser.parse_args()

    # 默认同时保留 header + payload（与旧行为一致）
    keep_header = True if (not FLAGS.keep_header and not FLAGS.keep_payload) else FLAGS.keep_header
    keep_payload = True if (not FLAGS.keep_header and not FLAGS.keep_payload) else FLAGS.keep_payload

    def _parse_int_list(s):
        return [int(x.strip()) for x in s.split(",") if x.strip()]

    if getattr(FLAGS, "run_vpn_tor_hp", False):
        run_vpn_tor_header_payload_suite(FLAGS)
        raise SystemExit(0)

    p_list = _parse_int_list(FLAGS.sweep_packet_nums)
    b_list = _parse_int_list(FLAGS.sweep_byte_nums)

    if FLAGS.input_root:
        run_sweep_multi_class(FLAGS, keep_header, keep_payload, p_list, b_list)
    else:
        run_sweep_single_input(FLAGS, keep_header, keep_payload, p_list, b_list)
    #export_dataset(dataset)

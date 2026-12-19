import logging
import os
import numpy as np
import binascii
import scapy.all as scapy
from tqdm import tqdm
import subprocess
import json
from PIL import Image
import random
import shutil
import argparse
import psutil
from collections import OrderedDict
from scapy.utils import PcapReader
HEADER_HEX_LEN = 160  # 固定header hex长度（80字节）

TARGET_FLOW_HEX_LEN = 6400  # 每个方向固定6400 hex chars（=3200字节，对应80x40）

DEFAULT_BYTE_NUM = 512  # 每个包：header(80B)+payload(560B) -> 640B，总=1280 hex chars


def _payload_hex_len_for_byte_num(byte_num: int) -> int:
    header_bytes = HEADER_HEX_LEN // 2
    payload_bytes = max(0, int(byte_num) - header_bytes)
    return payload_bytes * 2  # bytes -> hex chars


def raw_packet_to_string(
    packet,
    remove_ip: bool = True,
    keep_payload: bool = True,
    keep_header: bool = True,
    *,
    byte_num: int = DEFAULT_BYTE_NUM,
):
    """
    将单个数据包转换为固定长度 hex 字符串：
    - header: 固定 HEADER_HEX_LEN（若 keep_header=False 则用0填充）
    - payload: 长度由 byte_num 决定（若 keep_payload=False 则用0填充）
    """
    ip = packet["IP"]  # 仅处理IP包
    if remove_ip:
        PAD_IP_ADDR = "0.0.0.0"
        ip.src, ip.dst = PAD_IP_ADDR, PAD_IP_ADDR

    header = (binascii.hexlify(bytes(ip))).decode()
    header = header[:HEADER_HEX_LEN] if len(header) > HEADER_HEX_LEN else header + "0" * (HEADER_HEX_LEN - len(header))
    if not keep_header:
        header = "0" * HEADER_HEX_LEN

    payload_hex_len = _payload_hex_len_for_byte_num(byte_num)
    if keep_payload:
        try:
            payload = (binascii.hexlify(bytes(packet["Raw"]))).decode()
        except Exception:
            payload = ""
        # 兼容旧逻辑：有些情况下 IP hex 字符串里可能包含 Raw 对应的片段
        # （原实现用 replace 尝试去除），这里保留同样行为以减少分布变化。
        header = header.replace(payload, "")
        payload = payload[:payload_hex_len] if len(payload) > payload_hex_len else payload + "0" * (payload_hex_len - len(payload))
    else:
        payload = "0" * payload_hex_len

    return header, payload

def string_to_hex_array(flow_string):   # 将十六进制字符串转换为numpy数组
    return np.array([int(flow_string[i:i + 2], 16) for i in range(0, len(flow_string), 2)]) # 将每两个字符转换为一个整数


def enough_memory_for_file(file_path, factor=3):
    """
    检查是否有足够内存读取文件。
    factor=3 表示至少 3 倍文件大小的空闲内存（rdpcap 会展开包结构，占用更多内存）
    """
    file_size = os.path.getsize(file_path)
    mem = psutil.virtual_memory()
    return mem.available > file_size * factor

import glob

########################################
# 全局缓存：一级缓存（pcap文件 → packets列表）
########################################
#
# 方案 B：为避免“缓存不清空导致内存爆”，这里对 pcap_cache / session_cache 都做 LRU 上限。
# 你有 503Gi 内存，这里默认保留少量 pcap 与一定数量的 session 结果，既提速又不会无限增长。
#
PCAP_CACHE_MAX_PCAPS = int(os.environ.get("PCAP_CACHE_MAX_PCAPS", "4"))  # 最多缓存多少个 pcap 文件
SESSION_CACHE_MAX_ENTRIES = int(os.environ.get("SESSION_CACHE_MAX_ENTRIES", "5000"))  # 最多缓存多少条 session 过滤结果

pcap_cache = OrderedDict()      # pcap_file -> packets(list)

def load_pcap_cached(pcap_file):
    """只读取一次 pcap 文件，之后全在内存中复用"""
    global pcap_cache, session_cache

    # 命中则更新为最新使用
    if pcap_file in pcap_cache:
        pcap_cache.move_to_end(pcap_file)
        return pcap_cache[pcap_file]

    print(f"[LOAD PCAP] {pcap_file}")
    pcap_packets = scapy.rdpcap(pcap_file)
    pcap_cache[pcap_file] = pcap_packets
    pcap_cache.move_to_end(pcap_file)

    # LRU 逐出：限制 pcap_cache 大小，并清理该 pcap_file 相关的 session 缓存
    while len(pcap_cache) > PCAP_CACHE_MAX_PCAPS:
        old_pcap_file, _ = pcap_cache.popitem(last=False)
        # 清掉所有 key[0] 属于 old_pcap_file 的 session cache
        for k in list(session_cache.keys()):
            if k[0] == old_pcap_file:
                session_cache.pop(k, None)

    return pcap_packets

########################################
# 二级缓存（pcap + 五元组 → 匹配后的 packets）
########################################
session_cache = OrderedDict()  # (pcap_file, src_ip, src_port, dst_ip, dst_port, proto) -> matched_packets(list)

def filter_packets_by_tuple(packets, tuple_key):
    """匹配五元组，替代你原来的过滤逻辑"""
    src_ip, src_port = tuple_key[1], int(tuple_key[2])
    dst_ip, dst_port = tuple_key[3], int(tuple_key[4])
    proto = tuple_key[5].upper()

    matched = []
    for pkt in packets:
        try:
            if proto == 'TCP' and pkt.haslayer(scapy.TCP):
                if (pkt[scapy.IP].src == src_ip and pkt[scapy.IP].dst == dst_ip and
                    pkt[scapy.TCP].sport == src_port and pkt[scapy.TCP].dport == dst_port):
                    matched.append(pkt)

            elif proto == 'UDP' and pkt.haslayer(scapy.UDP):
                if (pkt[scapy.IP].src == src_ip and pkt[scapy.IP].dst == dst_ip and
                    pkt[scapy.UDP].sport == src_port and pkt[scapy.UDP].dport == dst_port):
                    matched.append(pkt)
        except:
            continue

    return matched


def get_session_packets(pcap_file, tuple_key):
    """缓存 session 匹配的结果，并使用 LRU 上限避免内存无限增长"""
    key = (pcap_file, tuple_key[1], tuple_key[2], tuple_key[3], tuple_key[4], tuple_key[5])

    if key in session_cache:
        session_cache.move_to_end(key)
        return session_cache[key]

    # load pcap from cache
    packets = load_pcap_cached(pcap_file)

    # filter only once
    matched = filter_packets_by_tuple(packets, tuple_key)

    session_cache[key] = matched
    session_cache.move_to_end(key)

    # LRU 逐出：限制 session_cache 大小
    while len(session_cache) > SESSION_CACHE_MAX_ENTRIES:
        session_cache.popitem(last=False)
    return matched
########################################
# 替换你原来的 read_5hp_list
########################################
def read_5hp_list(
    session_tuple_key,
    pcap_dir,
    start_time=None,
    end_time=None,
    if_augment=False,
    remove_ip=True,
    keep_payload=True,
    *,
    flow_packet_num: int = 5,
    byte_num: int = DEFAULT_BYTE_NUM,
    keep_header: bool = True,
):

    # 找到对应的 PCAP 文件
    filename = session_tuple_key[0]
    pcap_list = (glob.glob(os.path.join(pcap_dir, f"{filename}.pcap"))
                 + glob.glob(os.path.join(pcap_dir, f"{filename}.pcapng")))

    if not pcap_list:
        raise FileNotFoundError(f"没有找到 {filename}.pcap 或 pcapng")

    pcap_file = pcap_list[0]

    # ★ 使用缓存版 session 匹配
    matched_packets = get_session_packets(pcap_file, session_tuple_key)

    if not matched_packets:
        return []

    # 时间窗口过滤（小范围过滤，不影响速度）
    if start_time is not None or end_time is not None:
        first_time = matched_packets[0].time
        filtered_packets = []

        for pkt in matched_packets:
            rel_time = round(pkt.time - first_time, 6)

            if start_time is not None and rel_time < start_time:
                continue
            if end_time is not None and rel_time > end_time:
                continue

            filtered_packets.append(pkt)

        matched_packets = filtered_packets

    data = []
    payload_packets = [pkt for pkt in matched_packets if pkt.haslayer("Raw")]

    # keep_payload=False 时我们仍可能需要 header（因此选 matched_packets）
    if keep_payload:
        if len(payload_packets) >= flow_packet_num:
            selected_packets = payload_packets[:flow_packet_num]
        else:
            selected_packets = matched_packets[:flow_packet_num]
    else:
        selected_packets = matched_packets[:flow_packet_num]

    for packet in selected_packets:
        try:
            header, payload = raw_packet_to_string(
                packet,
                remove_ip=remove_ip,
                keep_payload=keep_payload,
                keep_header=keep_header,
                byte_num=byte_num,
            )
        except:
            header = "0" * HEADER_HEX_LEN
            payload_hex_len = _payload_hex_len_for_byte_num(byte_num)
            payload = "0" * payload_hex_len

        data.append(header + payload)

    flow_string = ''.join(data)
    flow_string = flow_string[:TARGET_FLOW_HEX_LEN] if len(flow_string) > TARGET_FLOW_HEX_LEN else flow_string.ljust(TARGET_FLOW_HEX_LEN, "0")

    return [{"data": string_to_hex_array(flow_string)}]

def reverse_session_tuple(session_tuple_key):
    filename = session_tuple_key[0]
    src_ip, src_port = session_tuple_key[3], session_tuple_key[4]  # ← 调换
    dst_ip, dst_port = session_tuple_key[1], session_tuple_key[2]  # ← 调换
    protocol = session_tuple_key[5]
    direction = "outbound" if session_tuple_key[6] == "inbound" else "inbound"
    ts = session_tuple_key[7]
    extra = session_tuple_key[8]

    return (filename, src_ip, src_port, dst_ip, dst_port, protocol, direction, ts, extra)
img_num = 0
batch_id = 0
folder_index = 0
current_output_dir = None


def reset_gray_image_counters():
    """每次新输出目录或新任务开始时调用，避免 batch_N 与 img_num 跨任务串联。"""
    global img_num, batch_id, folder_index, current_output_dir
    img_num = 0
    batch_id = 0
    folder_index = 0
    current_output_dir = None


"""将 pcap 文件转换为 数组/图像形式，用于模型训练"""
def pcap_to_array(
    window_id,
    session_tuple_key,
    pcap_dir,
    output_dir,
    start_time,
    end_time,
    if_augment=False,
    *,
    # 兼容旧调用：flow_packet_num / byte_num 是单值时同时用于 in/out
    flow_packet_num: int = None,
    byte_num: int = DEFAULT_BYTE_NUM,
    flow_packet_num_in: int = None,
    flow_packet_num_out: int = None,
    keep_header: bool = True,
    keep_payload: bool = True,
):
    # assert pcap_dir.split("/")[-1] == "flows_sampled"
    # image_dir = pcap_dir.replace("flows_sampled", "array_sampled")
    #flow_dir_names = os.listdir(pcap_dir)
    #for flow_dir_name in flow_dir_names:
        #os.makedirs(f"{output_dir}/{flow_dir_name}", exist_ok=True)
        #pcap_filenames = os.listdir(f"{pcap_dir}/{flow_dir_name}")
        #for pcap_filename in tqdm(pcap_filenames, desc=flow_dir_name):
    global img_num ,batch_id,folder_index ,current_output_dir
    # ==== 每1000张 切换新目录 =====
    if img_num % 1000 == 0:
        folder_index += 1
        batch_id=0
        current_output_dir = os.path.join(output_dir, f"batch_{folder_index}")
        os.makedirs(current_output_dir, exist_ok=True)
        print(f"\n========= NEW BATCH CREATED: {current_output_dir} =========\n")
    try:
        image_filename_in = f"{current_output_dir}/{batch_id}_{session_tuple_key[0]}_{session_tuple_key[1]}-{session_tuple_key[3]}_{window_id}.png"
        # image_filename_out = f"{output_dir}/{batch_id}_{session_tuple_key[0]}_{session_tuple_key[3]}-{session_tuple_key[1]}_{window_id}.png"
        # stat_filename_in = image_filename_in.replace(".png", ".json")
        # stat_filename_out = image_filename_out.replace(".png", ".json")
        batch_id+=1
        # 输入流
        _fpn_in = flow_packet_num if flow_packet_num_in is None else flow_packet_num_in
        _fpn_out = flow_packet_num if flow_packet_num_out is None else flow_packet_num_out
        if _fpn_in is None:
            _fpn_in = 5
        if _fpn_out is None:
            _fpn_out = 5

        # 读取 pcap：输入方向 selected_packets -> 固定长度 hex array
        res_in = read_5hp_list(
            session_tuple_key,
            pcap_dir,
            start_time=start_time,
            end_time=end_time,
            if_augment=False,
            remove_ip=True,
            keep_payload=keep_payload,
            flow_packet_num=_fpn_in,
            byte_num=byte_num,
            keep_header=keep_header,
        )
        session_tuple_key_out = reverse_session_tuple(session_tuple_key)
        # 输出流（reverse_session_tuple）
        res_out = read_5hp_list(
            session_tuple_key_out,
            pcap_dir,
            start_time=start_time,
            end_time=end_time,
            if_augment=False,
            remove_ip=True,
            keep_payload=keep_payload,
            flow_packet_num=_fpn_out,
            byte_num=byte_num,
            keep_header=keep_header,
        )
        flow_array_in = res_in[0]["data"]
        flow_array_out = res_out[0]["data"]

        # json_data_in = {
        #     "filename": session_tuple_key[0],
        #     "windows_index": window_id,
        #     "src_ip": session_tuple_key[1],
        #     "src_port": session_tuple_key[2],
        #     "dst_ip": session_tuple_key[3],
        #     "dst_port": session_tuple_key[4],
        #     "protocol": session_tuple_key[5],
        #     #"flow_data": flow_array.tolist(),  # 原来的其他信息
        #     "direction": session_tuple_key[6],
        #     "start_time": start_time,
        #     "end_time": end_time
        # }
        #将 hex array 转成 40x40 的灰度图像并保存
        flow_array_in = np.pad(flow_array_in, (0, 3200 - len(flow_array_in)), 'constant')
        flow_array_out = np.pad(flow_array_out, (0, 3200 - len(flow_array_out)), 'constant')
        combined_img_array = np.concatenate([flow_array_in, flow_array_out])
        # 生成大量样本时打印会非常拖慢
        image_in = Image.fromarray(combined_img_array.reshape(80, 80).astype(np.uint8))
        # image_out = Image.fromarray(flow_array_out.reshape(40, 80).astype(np.uint8))

        image_in.save(image_filename_in)

        # with open(stat_filename_in, "w") as f:
        #     json.dump(json_data_in, f, indent=2)
        # with open(stat_filename_out, "w") as f:
        #     json.dump(json_data_out, f, indent=2)
        img_num+=1
        # 同上：默认不打印
        if img_num==1000:
            pcap_cache.clear()
            session_cache.clear()
    except Exception as e:
        print("\n\n================ ERROR DETECTED ================")
        print(f"Session: {session_tuple_key}")
        print(f"Window: {window_id}, Time={start_time}-{end_time}")
        print(f"Output file: {image_filename_in}")
        print(f"PCAP dir: {pcap_dir}")
        print(f"Exception: {repr(e)}")
        print("===============================================\n\n")
        raise
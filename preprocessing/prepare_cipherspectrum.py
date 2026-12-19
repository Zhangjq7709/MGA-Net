#!/usr/bin/env python3
"""Prepare CipherSpectrum for the existing traffic pipeline.

Input layout::
    <root>/<cipher-suite>/<domain>/*.pcap

Output layout::
    <out>/pcap/classXX/*.pcap
    <out>/csv/{train,test}/classXX/*.csv

The class is the domain name (40-way classification); cipher suites are retained
as traffic sources and are not used as labels.  The generated CSV rows follow the
same nine metadata columns and timestamp/size layout consumed by
traffic_csv_convertermergernpy_t.py.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
import random
import shutil
from pathlib import Path

from scapy.layers.inet import IP, TCP, UDP
from scapy.utils import PcapReader


def iter_pcaps(root: Path):
    for suite in sorted(p for p in root.iterdir() if p.is_dir()):
        if suite.name.startswith("__"):
            continue
        for domain in sorted(p for p in suite.iterdir() if p.is_dir()):
            for pcap in sorted(domain.glob("*.pcap")):
                yield suite.name, domain.name, pcap
            for pcap in sorted(domain.glob("*.pcapng")):
                yield suite.name, domain.name, pcap


def safe_name(text: str) -> str:
    return "".join(c if c.isalnum() or c in "._-" else "_" for c in text)


def parse_pcap(pcap: Path, output_csv: Path, source_name: str):
    flows = {}
    with PcapReader(str(pcap)) as reader:
        for pkt in reader:
            if IP not in pkt:
                continue
            ip = pkt[IP]
            if TCP in pkt:
                proto = "TCP"; sport, dport = int(pkt[TCP].sport), int(pkt[TCP].dport)
            elif UDP in pkt:
                proto = "UDP"; sport, dport = int(pkt[UDP].sport), int(pkt[UDP].dport)
            else:
                proto = str(ip.proto); sport = dport = 0
            # Preserve both directions using the first observed endpoint as the
            # flow orientation; the reverse row is generated independently.
            key = (ip.src, sport, ip.dst, dport, proto)
            if key not in flows:
                flows[key] = {"start": float(pkt.time), "ts": [], "sizes": []}
            f = flows[key]
            f["ts"].append(round(float(pkt.time) - f["start"], 6))
            f["sizes"].append(int(len(ip)))

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        for (src, sport, dst, dport, proto), f in flows.items():
            direction = "outbound" if sport < dport else "inbound"
            writer.writerow([
                source_name, src, sport, dst, dport, proto, direction,
                f"{f['start']:.6f}", len(f["ts"]), *f["ts"], *f["sizes"]
            ])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path,
                    help="CipherSpectrum root containing suite/domain/PCAP")
    ap.add_argument("--out", required=True, type=Path,
                    help="Output staging root")
    ap.add_argument("--test-ratio", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--copy", action="store_true",
                    help="Copy PCAPs instead of creating hard links")
    args = ap.parse_args()
    random.seed(args.seed)

    records = {}
    for suite, domain, pcap in iter_pcaps(args.root):
        records.setdefault(domain, []).append((suite, pcap))
    domains = sorted(records)
    if not domains:
        raise SystemExit("No domain/PCAP files found under --root")
    print(f"Found {len(domains)} domain classes and {sum(map(len, records.values()))} PCAPs")

    class_map = {d: i for i, d in enumerate(domains)}
    (args.out / "class_map.csv").parent.mkdir(parents=True, exist_ok=True)
    with (args.out / "class_map.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(["class_id", "domain"])
        w.writerows((i, d) for d, i in class_map.items())

    total_pcaps = sum(len(v) for v in records.values())
    done_pcaps = 0
    for domain, items in records.items():
        print(f"[DOMAIN {class_map[domain]:02d}/{len(domains)-1:02d}] {domain}: {len(items)} PCAPs", flush=True)
        random.shuffle(items)
        cut = max(1, int(len(items) * (1 - args.test_ratio)))
        for split, subset in (("train", items[:cut]), ("test", items[cut:])):
            if not subset: subset = items[:1]
            cid = class_map[domain]
            # Keep all PCAPs for a domain in one class directory.  The existing
            # multi-class converter receives one pcap directory per class and
            # therefore needs the train/test CSV rows to resolve in the same
            # directory.
            pcap_dir = args.out / "pcap" / f"class{cid}"
            csv_path = args.out / "csv" / split / f"class{cid}" / f"{safe_name(domain)}.csv"
            if csv_path.exists(): csv_path.unlink()
            for suite, src in subset:
                # Include suite in the stem so names remain unique across suites.
                stem = f"{suite}__{src.name}"
                dst = pcap_dir / stem
                dst.parent.mkdir(parents=True, exist_ok=True)
                if args.copy:
                    shutil.copy2(src, dst)
                else:
                    try: os.link(src, dst)
                    except OSError: shutil.copy2(src, dst)
                parse_pcap(dst, csv_path, dst.stem)
                done_pcaps += 1
                if done_pcaps == 1 or done_pcaps % 100 == 0 or done_pcaps == total_pcaps:
                    print(f"[PROGRESS] {done_pcaps}/{total_pcaps} PCAPs "
                          f"({done_pcaps / total_pcaps:.1%})", flush=True)
    print(f"Wrote class map and staged data under {args.out}")


if __name__ == "__main__":
    main()

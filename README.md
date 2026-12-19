# MGA-Net

MGA-Net is a direction-aware, dual-channel representation and feature-fusion framework for encrypted network-traffic classification. Packet bytes, packet sizes, timing, and traffic direction are converted into complementary forward and reverse representations. A ResNet branch captures local spatial patterns, while a ViT branch models long-range dependencies. The projected features are then combined by the gated multi-head fusion module and passed to a classifier.

The framework is designed to evaluate both in-domain accuracy and cross-domain robustness on non-VPN, VPN, Tor, IoT, and TLS 1.3 encrypted traffic. The implementation used for the experiments in this repository is referred to as **MGA-Net**.

## Model overview

![MGA-Net model framework](assets/model_framework.png)

*Figure 1. Overview of the traffic representation, feature projection, and feature-fusion pipeline.*

## Repository layout

```text
MGA-Net/
├── preprocessing/       # PCAP/CSV preprocessing and representation generation
├── train/               # model training and evaluation scripts
├── assets/              # figures used by this README
├── checkpoints/         # local model checkpoints
├── pcap_data/           # local PCAP input data
├── data/                # generated representations 
└── logs/                # local training logs
```

All commands below use project-relative paths. Replace `/path/to/MGA-Net` with the local checkout directory.

## Datasets

The original datasets should be downloaded from their official project pages. Raw PCAP files are intentionally not included in this repository.

| Dataset | Description | Official link |
|---|---|---|
| CipherSpectrum | Balanced TLS 1.3 encrypted traffic from 40 domains and three cipher suites | [UNSW CipherSpectrum](https://cgi.cse.unsw.edu.au/~cspectrum/) |
| ISCX VPN-nonVPN 2016 | Labeled VPN and non-VPN traffic in PCAP/flow formats | [UNB/CIC VPN-nonVPN](https://www.unb.ca/cic/datasets/vpn.html) |
| ISCX Tor-nonTor 2016 | Labeled Tor and non-Tor traffic | [UNB/CIC dataset catalogue](https://www.unb.ca/cic/datasets/) |
| ToN-IoT | IoT/IIoT telemetry, operating-system, and network-traffic data | [UNSW ToN-IoT](https://research.unsw.edu.au/projects/toniot-datasets) |

After downloading the data, put the original PCAP files under `pcap_data/` and keep the generated files under `data/`.

## Environment

```bash
cd /path/to/MGA-Net
conda activate MGA_Net
pip install -r requirements.txt
```

The benchmark environment used in the experiments was Python 3.9, PyTorch 2.1.0, and CUDA 11.8. GPU-enabled packages are optional for preprocessing, but recommended for training.

## CipherSpectrum

### Preprocessing

Place the downloaded PCAP files under `pcap_data/cipherspectrum/`.

```bash
python -u preprocessing/prepare_cipherspectrum.py \
  --root ./pcap_data/cipherspectrum \
  --out ./data/cipherspectrum/staging \
  --test-ratio 0.2 \
  --seed 2026 \
  --copy

python -u preprocessing/traffic_csv_convertermergernpy_t.py \
  --input_root ./data/cipherspectrum/staging/csv \
  --num_classes 20 \
  --splits train,test \
  --pcap_dir ./data/cipherspectrum/staging/pcap \
  --out_root ./data/cipherspectrum/representations \
  --sweep_packet_nums 10 \
  --sweep_byte_nums 1280 \
  --train_target_size 1000 \
  --test_target_size 1000 \
  --batch_size 1000 \
  --keep_header \
  --keep_payload

python -u preprocessing/resize_cipherspectrum_npy.py \
  --input_root ./data/cipherspectrum/representations/p10_b1280 \
  --output_root ./data/cipherspectrum/representations_npy \
  --num_classes 20 \
  --size 224 \
  --chunk_size 64 \
  --threads 16 \
  --device cuda \
  --dtype float16
```

### Training

```bash
python -u train/train_cipherspectrum_resnet34_only.py \
  --data_root ./data/cipherspectrum/representations_npy \
  --output_dir ./data/log/cipherspectrum_resnet34_20class \
  --num_classes 20 \
  --epochs 20 \
  --batch_size 8 \
  --image_size 224 \
  --workers 0 \
  --seed 43

python -u train/train_cipherspectrum_vit_flowaware.py \
  --data_root ./data/cipherspectrum/representations_npy \
  --output_dir ./data/log/cipherspectrum_vit_20class \
  --num_classes 20 \
  --epochs 100 \
  --batch_size 32 \
  --workers 0 \
  --seed 43

python -u train/train_cipherspectrum_fusion.py \
  --data_root ./data/cipherspectrum/representations_npy \
  --resnet_checkpoint ./checkpoints/best_resnet34_cipherspectrum.pth \
  --vit_checkpoint ./checkpoints/best_vit.pth \
  --output_dir ./data/log/cipherspectrum_fusion_20class \
  --num_classes 20 \
  --epochs 30 \
  --batch_size 32 \
  --workers 0
```

The fusion run expects the ResNet and ViT checkpoints produced by the two preceding runs. Checkpoint files are not included in the repository.

## Non-VPN traffic

Use five class directories (`class0`--`class4`) under `data/non-vpn/csv/` and put the corresponding PCAP files under `pcap_data/non-vpn/`.

```bash
python -u preprocessing/traffic_csv_convertermergernpy_t.py \
  --input_root ./data/non-vpn/csv \
  --num_classes 5 \
  --splits train,test \
  --pcap_dir ./pcap_data/non-vpn \
  --out_root ./data/non-vpn/preprocessed \
  --sweep_packet_nums 5 \
  --sweep_byte_nums 169 \
  --train_target_size 1000 \
  --test_target_size 1000 \
  --batch_size 1000 \
  --keep_header \
  --keep_payload
```

Before training, set the `data_root` and `num_classes` values in `train/Concat_nonVPN.py` to the relative paths above, then run:

```bash
python -u train/Concat_nonVPN.py 2>&1 | tee ./logs/nonvpn_train.log
```

## VPN traffic

Use four class directories (`class0`--`class3`) under `data/iscx-vpn/csv/`. If the downloaded labels are named `class1`--`class4`, renumber them once or update the label mapping consistently in the training configuration.

```bash
python -u preprocessing/traffic_csv_convertermergernpy_t.py \
  --input_root ./data/iscx-vpn/csv \
  --num_classes 4 \
  --splits train,test \
  --pcap_dir ./pcap_data/iscx-vpn \
  --out_root ./data/iscx-vpn/preprocessed \
  --sweep_packet_nums 5 \
  --sweep_byte_nums 169 \
  --train_target_size 1000 \
  --test_target_size 1000 \
  --batch_size 1000 \
  --keep_header \
  --keep_payload
```

Set the relative `data_root` and `num_classes=4` in `train/fusion_model_vpn.py`, then run:

```bash
python -u train/fusion_model_vpn.py 2>&1 | tee ./logs/vpn_train.log
```

## Tor traffic

Use five class directories (`class0`--`class4`) under `data/iscx-tor/csv/` and put the PCAP files under `pcap_data/iscx-tor/`.

```bash
python -u preprocessing/traffic_csv_convertermergernpy_t.py \
  --input_root ./data/iscx-tor/csv \
  --num_classes 5 \
  --splits train,test \
  --pcap_dir ./pcap_data/iscx-tor \
  --out_root ./data/iscx-tor/preprocessed \
  --sweep_packet_nums 5 \
  --sweep_byte_nums 169 \
  --train_target_size 1000 \
  --test_target_size 1000 \
  --batch_size 1000 \
  --keep_header \
  --keep_payload
```

Set the relative `data_root` and `num_classes=5` in `train/fusion_model_tor.py`, then run:

```bash
python -u train/fusion_model_tor.py 2>&1 | tee ./logs/tor_train.log
```

## ToN-IoT

Use six class directories (`class0`--`class5`) under `data/ton-iot/csv/` and put the PCAP files under `pcap_data/ton-iot/`.

```bash
python -u preprocessing/traffic_csv_convertermergernpy_t.py \
  --input_root ./data/ton-iot/csv \
  --num_classes 6 \
  --splits train,test \
  --pcap_dir ./pcap_data/ton-iot \
  --out_root ./data/ton-iot/preprocessed \
  --sweep_packet_nums 5 \
  --sweep_byte_nums 169 \
  --train_target_size 1000 \
  --test_target_size 1000 \
  --batch_size 1000 \
  --min_packets 10 \
  --keep_header \
  --keep_payload
```

Set the relative `data_root` and `num_classes=6` in `train/fusion_model_lot.py`, then run:

```bash
python -u train/fusion_model_lot.py 2>&1 | tee ./logs/ton_iot_train.log
```

## Reproducibility and data policy

Use the same random seed, split ratio, packet limit, byte limit, and class mapping for all comparisons. Raw PCAP files, generated arrays, checkpoints, and experiment logs should remain local and should not be committed to GitHub.

Recommended `.gitignore` entries:

```gitignore
pcap_data/
data/
logs/
checkpoints/
__pycache__/
*.log
```

## Citation

If you use MGA-Net or the released preprocessing pipeline, please cite the accompanying paper and the original dataset papers listed on the official dataset pages above.

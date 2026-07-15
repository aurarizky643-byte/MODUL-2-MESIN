import torch
import torch.nn as nn
import math

print("="*60)
print("ANALISIS A3: Modifikasi Detection Head + Orientasi Mobil")
print("="*60)

NUM_CLASSES = 20
IN_FEATURES = 128 * 7 * 7 # Contoh output dari backbone

# 1. Head Original (Hanya Box + Kelas)
class OriginalDetectionHead(nn.Module):
    def __init__(self, in_features, num_classes):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Linear(256, 4 + num_classes) # 4 Bbox + 20 Kelas
        )
    def forward(self, x): return self.fc(x)

# 2. Head Modifikasi (Box + Kelas + Orientasi Sin/Cos)
class OrientedDetectionHead(nn.Module):
    def __init__(self, in_features, num_classes):
        super().__init__()
        self.flatten = nn.Flatten()
        self.shared_fc = nn.Sequential(nn.Linear(in_features, 256), nn.ReLU())
        
        # Dipecah menjadi 3 sub-head
        self.bbox_head = nn.Linear(256, 4)           # x, y, w, h
        self.class_head = nn.Linear(256, num_classes) # probabilitas kelas
        self.orient_head = nn.Linear(256, 2)         # sin(theta), cos(theta)
        
    def forward(self, x):
        feat = self.shared_fc(self.flatten(x))
        return self.bbox_head(feat), self.class_head(feat), self.orient_head(feat)

# --- SIMULASI ---
head_lama = OriginalDetectionHead(IN_FEATURES, NUM_CLASSES)
head_baru = OrientedDetectionHead(IN_FEATURES, NUM_CLASSES)

param_lama = sum(p.numel() for p in head_lama.parameters())
param_baru = sum(p.numel() for p in head_baru.parameters())

print("\n[Parameter Count]")
print(f"Head Original : {param_lama:,} parameter")
print(f"Head + Orient : {param_baru:,} parameter")
print(f"Penambahan    : {param_baru - param_lama:,} parameter")

print("\n[Forward Pass Demo]")
dummy_feature_map = torch.randn(4, 128, 7, 7) # Batch=4
print(f"Input Feature Map : {list(dummy_feature_map.shape)}")

out_lama = head_lama(dummy_feature_map)
print(f"Output Head Lama  : {list(out_lama.shape)} -> Berisi BBox dan Kelas gabungan")

bbox, cls, orient = head_baru(dummy_feature_map)
print(f"\nOutput Head Baru  :")
print(f"  - bbox_pred   : {list(bbox.shape)} -> (x, y, w, h)")
print(f"  - class_pred  : {list(cls.shape)} -> (Logit per kelas)")
print(f"  - orient_pred : {list(orient.shape)} -> (sin \u03b8, cos \u03b8)")

# Hitung sudut dari sin dan cos
angles_rad = torch.atan2(orient[:, 0], orient[:, 1])
angles_deg = torch.rad2deg(angles_rad)
print(f"  - Angle (deg) : Contoh prediksi sudut: {angles_deg.detach().numpy().round(1)}")

print("\n[Penjelasan Modifikasi]")
print("1. Orientasi ditebak menggunakan 2 nilai (Sin dan Cos) untuk mencegah error pada sudut 360/0 derajat.")
print("2. Loss function nantinya akan ditambah: L_total = L_cls + L_bbox + L_orient")
print("3. Data yang dibutuhkan: Dataset yang memiliki label tambahan sudut objek (seperti dataset KITTI).")
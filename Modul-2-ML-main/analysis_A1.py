import torch
import torchvision.models as models
import timm
import time

print("="*60)
print("ANALISIS A1: Perbandingan Backbone")
print("ResNet-18 vs EfficientNet-B0")
print("="*60)

# 1. Menghitung jumlah parameter
def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

# 2. Mengukur kecepatan (Latency)
def measure_latency(model, input_tensor, runs=50):
    model.eval()
    with torch.no_grad():
        # Pemanasan (Warm-up)
        for _ in range(10):
            _ = model(input_tensor)
        
        # Pengukuran inti
        start_time = time.time()
        for _ in range(runs):
            _ = model(input_tensor)
        end_time = time.time()
        
    return ((end_time - start_time) / runs) * 1000 # dalam milidetik (ms)

print("\n[1/2] Memuat model...")
resnet18 = models.resnet18(weights="DEFAULT")
efficientnet_b0 = timm.create_model('efficientnet_b0', pretrained=True)

print("[2/2] Mengukur metrik (Mohon tunggu sebentar)...")
dummy_input = torch.randn(1, 3, 224, 224)

param_res = count_parameters(resnet18) / 1e6
param_eff = count_parameters(efficientnet_b0) / 1e6

lat_res = measure_latency(resnet18, dummy_input)
lat_eff = measure_latency(efficientnet_b0, dummy_input)

print("\n[Hasil Perbandingan]")
print("="*60)
print(f"{'Metric':<25} | {'ResNet-18':<15} | {'EfficientNet-B0':<15}")
print("-" * 60)
print(f"{'Parameter (Trainable)':<25} | {param_res:.2f} M         | {param_eff:.2f} M")
print(f"{'Latency Rata-rata (CPU)':<25} | {lat_res:.2f} ms         | {lat_eff:.2f} ms")
print("="*60)

print("\nKESIMPULAN ANALISIS:")
print(f"- ResNet-18 memiliki parameter {param_res/param_eff:.1f}x LEBIH BANYAK dari EfficientNet-B0.")
print("- Untuk Mobile Device, EfficientNet-B0 jauh lebih disarankan karena lebih ringan,")
print("  menghemat baterai, dan ukuran aplikasi akan jauh lebih kecil.")

print("\n" + "-"*60)
print("DEMO: Mengambil Backbone (Tanpa Head) menggunakan TIMM")
print("-" * 60)
backbone_only = timm.create_model('efficientnet_b0', pretrained=True, features_only=True)
features = backbone_only(dummy_input)

print("Jumlah feature map stages:", len(features))
for i, f in enumerate(features):
    print(f"  Stage {i}: shape = {list(f.shape)}")
print("\nFeature maps ini yang akan masuk ke Detection/Segmentation Head!")
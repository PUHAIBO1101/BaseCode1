#!/usr/bin/env python3
"""
检查GPU和训练状态
"""
import torch
import psutil
import os

print("=" * 70)
print("🔍 系统状态检查")
print("=" * 70)

# 检查CUDA
print("\n[1] CUDA状态:")
print(f"  CUDA可用: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"  CUDA版本: {torch.version.cuda}")
    print(f"  GPU数量: {torch.cuda.device_count()}")
    print(f"  当前GPU: {torch.cuda.current_device()}")
    print(f"  GPU名称: {torch.cuda.get_device_name(0)}")
    
    # GPU内存
    print(f"\n[2] GPU内存:")
    mem_allocated = torch.cuda.memory_allocated(0) / 1024**3
    mem_reserved = torch.cuda.memory_reserved(0) / 1024**3
    mem_total = torch.cuda.get_device_properties(0).total_memory / 1024**3
    
    print(f"  已分配: {mem_allocated:.2f} GB")
    print(f"  已保留: {mem_reserved:.2f} GB")
    print(f"  总内存: {mem_total:.2f} GB")
    print(f"  使用率: {(mem_allocated/mem_total)*100:.1f}%")
    
    if mem_allocated / mem_total > 0.9:
        print("  ⚠️ 警告: GPU内存使用率超过90%，可能导致卡顿")

# 检查CPU和内存
print(f"\n[3] CPU和系统内存:")
print(f"  CPU使用率: {psutil.cpu_percent()}%")
mem = psutil.virtual_memory()
print(f"  内存使用: {mem.percent}%")
print(f"  可用内存: {mem.available / 1024**3:.2f} GB")

if mem.percent > 90:
    print("  ⚠️ 警告: 系统内存使用率超过90%")

# 检查进程
print(f"\n[4] Python进程:")
current_process = psutil.Process(os.getpid())
print(f"  当前进程内存: {current_process.memory_info().rss / 1024**3:.2f} GB")
print(f"  CPU使用: {current_process.cpu_percent()}%")

print("\n" + "=" * 70)
print("💡 建议:")
print("=" * 70)

if torch.cuda.is_available():
    if mem_allocated / mem_total > 0.8:
        print("  - 减小batch_size（当前64，建议改为32或16）")
        print("  - 重启训练前清理GPU: torch.cuda.empty_cache()")
    else:
        print("  - GPU状态正常")
else:
    print("  - 未检测到GPU，使用CPU训练会很慢")

if mem.percent > 80:
    print("  - 系统内存紧张，关闭其他程序")
else:
    print("  - 系统内存充足")

print("\n如果训练卡住:")
print("  1. 按Ctrl+C停止训练")
print("  2. 减小batch_size或num_data")
print("  3. 重新运行训练")

print("=" * 70)

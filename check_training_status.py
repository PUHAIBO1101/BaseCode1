#!/usr/bin/env python3
"""
检查训练状态
"""
import os
import json
from pathlib import Path
from datetime import datetime

def check_training_status():
    print("=" * 70)
    print("📊 训练状态检查")
    print("=" * 70)
    
    # 检查模型文件
    print("\n[1] 模型文件:")
    print("-" * 70)
    
    model_files = {
        "last_ddpm.pth": "最新模型",
        "non_ema_model_state_dict.pth": "非EMA模型",
        "full_trained_model.pth": "完整训练模型",
    }
    
    for filename, desc in model_files.items():
        if os.path.exists(filename):
            size = os.path.getsize(filename) / (1024**3)
            mtime = datetime.fromtimestamp(os.path.getmtime(filename))
            print(f"✓ {filename}")
            print(f"  描述: {desc}")
            print(f"  大小: {size:.2f} GB")
            print(f"  更新时间: {mtime.strftime('%Y-%m-%d %H:%M:%S')}")
        else:
            print(f"✗ {filename} (不存在)")
    
    # 检查checkpoint文件
    print("\n[2] 训练检查点:")
    print("-" * 70)
    
    checkpoints = list(Path(".").glob("checkpoint_epoch_*.pth"))
    if checkpoints:
        checkpoints.sort(key=lambda x: os.path.getmtime(x), reverse=True)
        print(f"找到 {len(checkpoints)} 个检查点:")
        for cp in checkpoints[:5]:  # 只显示最新的5个
            size = os.path.getsize(cp) / (1024**3)
            mtime = datetime.fromtimestamp(os.path.getmtime(cp))
            print(f"  - {cp.name}")
            print(f"    大小: {size:.2f} GB, 时间: {mtime.strftime('%Y-%m-%d %H:%M:%S')}")
    else:
        print("未找到检查点文件")
    
    # 检查wandb运行记录
    print("\n[3] 训练记录 (WandB):")
    print("-" * 70)
    
    wandb_dir = Path("wandb")
    if wandb_dir.exists():
        runs = list(wandb_dir.glob("offline-run-*"))
        runs.sort(key=lambda x: os.path.getmtime(x), reverse=True)
        
        print(f"找到 {len(runs)} 次训练运行")
        print("\n最近的5次运行:")
        
        for i, run in enumerate(runs[:5], 1):
            mtime = datetime.fromtimestamp(os.path.getmtime(run))
            print(f"\n  {i}. {run.name}")
            print(f"     时间: {mtime.strftime('%Y-%m-%d %H:%M:%S')}")
            
            # 尝试读取summary
            summary_file = run / "files" / "wandb-summary.json"
            if summary_file.exists():
                try:
                    with open(summary_file, 'r') as f:
                        summary = json.load(f)
                        if 'epoch' in summary:
                            print(f"     Epoch: {summary.get('epoch', 'N/A')}")
                        if 'loss' in summary:
                            print(f"     Loss: {summary.get('loss', 'N/A'):.4f}")
                except:
                    pass
            
            # 检查config
            config_file = run / "files" / "config.yaml"
            if config_file.exists():
                try:
                    with open(config_file, 'r') as f:
                        content = f.read()
                        if 'epoch:' in content:
                            for line in content.split('\n'):
                                if 'epoch:' in line and 'value:' in line:
                                    epoch_val = line.split('value:')[1].strip()
                                    print(f"     配置轮数: {epoch_val}")
                                    break
                        if 'num_data:' in content:
                            for line in content.split('\n'):
                                if 'num_data:' in line and 'value:' in line:
                                    num_data = line.split('value:')[1].strip()
                                    print(f"     任务数: {num_data}")
                                    break
                except:
                    pass
    else:
        print("未找到wandb目录")
    
    # 总结
    print("\n" + "=" * 70)
    print("📋 训练总结")
    print("=" * 70)
    
    # 分析最新模型
    if os.path.exists("last_ddpm.pth"):
        mtime = datetime.fromtimestamp(os.path.getmtime("last_ddpm.pth"))
        print(f"\n✓ 最新模型: last_ddpm.pth")
        print(f"  更新时间: {mtime.strftime('%Y-%m-%d %H:%M:%S')}")
        
        # 计算距离现在多久
        now = datetime.now()
        delta = now - mtime
        if delta.total_seconds() < 3600:
            print(f"  距今: {delta.total_seconds()/60:.0f}分钟前")
        elif delta.total_seconds() < 86400:
            print(f"  距今: {delta.total_seconds()/3600:.1f}小时前")
        else:
            print(f"  距今: {delta.days}天前")
    
    # 推测训练状态
    print("\n📊 训练状态推测:")
    
    if checkpoints:
        latest_cp = max(checkpoints, key=lambda x: os.path.getmtime(x))
        epoch_num = int(latest_cp.stem.split('_')[-1])
        print(f"  - 最新检查点: Epoch {epoch_num}")
    
    if os.path.exists("last_ddpm.pth"):
        print(f"  - 状态: 训练已完成或已保存")
    else:
        print(f"  - 状态: 未开始训练")
    
    print("\n" + "=" * 70)

if __name__ == "__main__":
    check_training_status()

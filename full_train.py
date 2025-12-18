#!/usr/bin/env python3
"""
完整训练脚本 - 50 epochs, 10个任务
"""
import os
import logging
import random
import time
from datetime import datetime

import hydra
import numpy as np
import wandb
from omegaconf import DictConfig, OmegaConf
import torch
from tqdm import tqdm

log = logging.getLogger(__name__)

# 注册add解析器
OmegaConf.register_new_resolver("add", lambda *numbers: sum(numbers))

def set_seed_everywhere(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)

@hydra.main(config_path="config", config_name="full_train", version_base=None)
def main(cfg: DictConfig) -> None:
    
    print("=" * 70)
    print("🚀 开始完整训练")
    print("=" * 70)
    print(f"训练配置:")
    print(f"  - 训练轮数: {cfg.epoch}")
    print(f"  - 任务数量: {cfg.num_data}")
    print(f"  - Batch Size: {cfg.train_batch_size}")
    print(f"  - 设备: {cfg.device}")
    print(f"  - 扩散步数: {cfg.diff_steps}")
    print("=" * 70)
    
    set_seed_everywhere(cfg.seed)
    
    # 初始化wandb
    wandb.config = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
    run = wandb.init(
        project=cfg.wandb.project,
        entity=cfg.wandb.entity,
        mode=cfg.wandb.mode,
        config=wandb.config
    )
    
    # 初始化agent
    print("\n[1/3] 初始化模型...")
    agent = hydra.utils.instantiate(cfg.agents)
    
    # 检查是否有之前的模型可以继续训练
    if os.path.exists("last_ddpm.pth"):
        print("✓ 发现之前的模型权重，加载继续训练...")
        agent.model.load_state_dict(torch.load("last_ddpm.pth"))
        print("✓ 模型权重加载成功")
    else:
        print("✓ 从头开始训练")
    
    print(f"✓ 模型初始化完成")
    print(f"  - 参数量: {sum(p.numel() for p in agent.model.parameters()) / 1e6:.1f}M")
    
    # 训练
    print("\n[2/3] 开始训练...")
    print(f"预计训练时间: {cfg.epoch * 1.5:.0f}-{cfg.epoch * 2:.0f}分钟")
    print("-" * 70)
    
    start_time = time.time()
    loss_history = []
    
    for epoch in tqdm(range(cfg.epoch), desc="训练进度"):
        epoch_start = time.time()
        
        # 训练一个epoch
        agent.train_vision_agent()
        
        # 获取当前损失
        current_loss = agent.loss_log[-1] if hasattr(agent, 'loss_log') and agent.loss_log else 0
        loss_history.append(current_loss)
        
        epoch_time = time.time() - epoch_start
        elapsed_time = time.time() - start_time
        remaining_epochs = cfg.epoch - epoch - 1
        eta = remaining_epochs * (elapsed_time / (epoch + 1))
        
        # 每5个epoch打印一次详细信息
        if (epoch + 1) % 5 == 0:
            print(f"\nEpoch {epoch + 1}/{cfg.epoch}:")
            print(f"  Loss: {current_loss:.4f}")
            print(f"  用时: {epoch_time:.1f}秒")
            print(f"  已用时间: {elapsed_time/60:.1f}分钟")
            print(f"  预计剩余: {eta/60:.1f}分钟")
            
            # 保存中间模型
            if (epoch + 1) % 10 == 0:
                checkpoint_name = f"checkpoint_epoch_{epoch+1}.pth"
                agent.store_model_weights(agent.working_dir, sv_name=checkpoint_name)
                print(f"  ✓ 保存检查点: {checkpoint_name}")
    
    # 保存最终模型
    print("\n[3/3] 保存模型...")
    agent.store_model_weights(agent.working_dir, sv_name="last_ddpm.pth")
    agent.store_model_weights(agent.working_dir, sv_name="full_trained_model.pth")
    
    total_time = time.time() - start_time
    
    print("\n" + "=" * 70)
    print("✓ 训练完成！")
    print("=" * 70)
    print(f"总训练时间: {total_time/60:.1f}分钟")
    print(f"初始损失: {loss_history[0]:.4f}")
    print(f"最终损失: {loss_history[-1]:.4f}")
    print(f"损失下降: {(1 - loss_history[-1]/loss_history[0])*100:.1f}%")
    print(f"\n模型已保存:")
    print(f"  - last_ddpm.pth (最新模型)")
    print(f"  - full_trained_model.pth (完整训练模型)")
    print("=" * 70)
    
    wandb.finish()

if __name__ == "__main__":
    main()

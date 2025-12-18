#!/usr/bin/env python3
"""
创建模拟数据用于测试
"""
import h5py
import numpy as np
import os
import cv2

def create_dummy_dataset():
    """创建一个简单的模拟数据集"""
    
    # 确保目录存在
    os.makedirs("data/libero/libero_goal", exist_ok=True)
    
    # 创建模拟数据文件
    filename = "data/libero/libero_goal/dummy_task.hdf5"
    
    with h5py.File(filename, 'w') as f:
        # 创建data组
        data_group = f.create_group('data')
        
        # 创建几个演示
        for demo_idx in range(3):  # 3个演示
            demo_name = f'demo_{demo_idx}'
            demo_group = data_group.create_group(demo_name)
            
            # 序列长度
            seq_len = 50
            
            # 创建观测数据
            obs_group = demo_group.create_group('obs')
            
            # RGB图像数据 (T, H, W, C) - 创建更真实的渐变图像
            # 创建一个简单的场景：桌面 + 物体
            agentview_rgb = np.zeros((seq_len, 128, 128, 3), dtype=np.uint8)
            eye_in_hand_rgb = np.zeros((seq_len, 128, 128, 3), dtype=np.uint8)
            
            for t in range(seq_len):
                # Agentview: 模拟从上方看桌面
                # 背景 - 桌面 (棕色)
                agentview_rgb[t, :, :] = [139, 90, 60]
                # 添加一个移动的物体 (红色方块)
                obj_x = int(40 + t * 1.5)  # 物体随时间移动
                obj_y = 50
                agentview_rgb[t, obj_y:obj_y+20, obj_x:obj_x+20] = [200, 50, 50]
                # 添加目标位置 (绿色圆圈)
                cv2.circle(agentview_rgb[t], (100, 60), 15, (50, 200, 50), 2)
                
                # Eye-in-hand: 模拟从手部相机看
                # 背景 (浅灰色)
                eye_in_hand_rgb[t, :, :] = [180, 180, 180]
                # 添加夹爪的视觉效果 (深灰色边框)
                cv2.rectangle(eye_in_hand_rgb[t], (10, 10), (118, 118), (80, 80, 80), 3)
                # 添加物体 (随着时间变大，模拟接近)
                scale = 1 + t * 0.02
                obj_size = int(15 * scale)
                obj_center = (64, 64)
                cv2.circle(eye_in_hand_rgb[t], obj_center, obj_size, (200, 50, 50), -1)
            
            obs_group.create_dataset('agentview_rgb', data=agentview_rgb)
            obs_group.create_dataset('eye_in_hand_rgb', data=eye_in_hand_rgb)
            
            # 低维状态数据
            ee_pos = np.random.randn(seq_len, 3).astype(np.float32)
            ee_ori = np.random.randn(seq_len, 4).astype(np.float32)  # 四元数
            gripper_states = np.random.randn(seq_len, 2).astype(np.float32)
            joint_states = np.random.randn(seq_len, 7).astype(np.float32)
            
            obs_group.create_dataset('ee_pos', data=ee_pos)
            obs_group.create_dataset('ee_ori', data=ee_ori)
            obs_group.create_dataset('gripper_states', data=gripper_states)
            obs_group.create_dataset('joint_states', data=joint_states)
            
            # 动作数据
            actions = np.random.randn(seq_len, 7).astype(np.float32)
            demo_group.create_dataset('actions', data=actions)
            
            # 状态数据
            states = np.random.randn(seq_len, 110).astype(np.float32)
            demo_group.create_dataset('states', data=states)
            
            # 奖励和完成标志
            rewards = np.random.randn(seq_len).astype(np.float32)
            dones = np.zeros(seq_len, dtype=bool)
            dones[-1] = True  # 最后一步完成
            
            demo_group.create_dataset('rewards', data=rewards)
            demo_group.create_dataset('dones', data=dones)
            
            # 任务ID
            task_id = np.full(seq_len, demo_idx, dtype=np.int32)
            demo_group.create_dataset('task_id', data=task_id)
            
            # 添加num_samples属性
            demo_group.attrs['num_samples'] = seq_len
    
    print(f"创建模拟数据集: {filename}")
    print(f"包含 3 个演示，每个演示 50 个时间步")

if __name__ == "__main__":
    create_dummy_dataset()
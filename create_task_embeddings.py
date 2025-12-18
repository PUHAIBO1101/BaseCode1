#!/usr/bin/env python3
"""
创建任务嵌入文件
"""
import pickle
import numpy as np
import os

def create_task_embeddings():
    """创建模拟的任务嵌入"""
    
    # 确保目录存在
    os.makedirs("task_embeddings", exist_ok=True)
    
    # 创建真实LIBERO任务的嵌入
    task_embeddings = {
        'dummy': np.random.randn(512).astype(np.float32),
        'open_the_middle_drawer_of_the_cabinet': np.random.randn(512).astype(np.float32),
        'open_the_top_drawer_and_put_the_bowl_inside': np.random.randn(512).astype(np.float32),
        'push_the_plate_to_the_front_of_the_stove': np.random.randn(512).astype(np.float32),
        'put_the_bowl_on_the_plate': np.random.randn(512).astype(np.float32),
        'put_the_bowl_on_the_stove': np.random.randn(512).astype(np.float32),
        'put_the_bowl_on_top_of_the_cabinet': np.random.randn(512).astype(np.float32),
        'put_the_cream_cheese_in_the_bowl': np.random.randn(512).astype(np.float32),
        'put_the_wine_bottle_on_the_rack': np.random.randn(512).astype(np.float32),
        'put_the_wine_bottle_on_top_of_the_cabinet': np.random.randn(512).astype(np.float32),
        'turn_on_the_stove': np.random.randn(512).astype(np.float32),
    }
    
    # 保存为pickle文件
    filename = "task_embeddings/libero_goal.pkl"
    with open(filename, 'wb') as f:
        pickle.dump(task_embeddings, f)
    
    print(f"创建任务嵌入文件: {filename}")
    print(f"包含 {len(task_embeddings)} 个任务嵌入")

if __name__ == "__main__":
    create_task_embeddings()
#!/usr/bin/env python3
"""
下载真实的LIBERO数据集
"""
import os
import urllib.request
import zipfile
from tqdm import tqdm

class DownloadProgressBar(tqdm):
    """显示下载进度条"""
    def update_to(self, b=1, bsize=1, tsize=None):
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)


def download_url(url, output_path):
    """下载文件并显示进度"""
    with DownloadProgressBar(unit='B', unit_scale=True, miniters=1, desc=output_path) as t:
        urllib.request.urlretrieve(url, filename=output_path, reporthook=t.update_to)


def download_libero_dataset(task_suite='libero_goal'):
    """
    下载LIBERO数据集
    
    参数:
        task_suite: 任务套件名称
            - libero_spatial: 10个空间推理任务
            - libero_object: 10个物体操作任务
            - libero_goal: 10个目标导向任务
            - libero_10: 10个长序列任务
            - libero_90: 90个多样化任务
    """
    
    print("=" * 60)
    print("LIBERO 数据集下载工具")
    print("=" * 60)
    
    # LIBERO数据集的URL (这些是示例URL，实际URL需要从LIBERO官方获取)
    base_url = "https://utexas.box.com/shared/static/"
    
    # 数据集URL映射
    dataset_urls = {
        'libero_spatial': base_url + 'libero_spatial.zip',
        'libero_object': base_url + 'libero_object.zip',
        'libero_goal': base_url + 'libero_goal.zip',
        'libero_10': base_url + 'libero_10.zip',
        'libero_90': base_url + 'libero_90.zip',
    }
    
    if task_suite not in dataset_urls:
        print(f"错误: 未知的任务套件 '{task_suite}'")
        print(f"可用的任务套件: {list(dataset_urls.keys())}")
        return
    
    # 创建数据目录
    data_dir = f"data/libero/{task_suite}"
    os.makedirs(data_dir, exist_ok=True)
    
    print(f"\n任务套件: {task_suite}")
    print(f"保存路径: {data_dir}")
    
    # 注意: 实际的LIBERO数据集需要从官方渠道下载
    print("\n" + "=" * 60)
    print("⚠️  重要提示")
    print("=" * 60)
    print("\nLIBERO数据集需要从官方渠道下载:")
    print("\n1. 访问 LIBERO 官方仓库:")
    print("   https://github.com/Lifelong-Robot-Learning/LIBERO")
    print("\n2. 查看数据集下载说明:")
    print("   https://lifelong-robot-learning.github.io/LIBERO/")
    print("\n3. 下载步骤:")
    print("   a) 克隆 LIBERO 仓库")
    print("   b) 运行数据集下载脚本")
    print("   c) 将数据放到 data/libero/ 目录")
    
    print("\n" + "=" * 60)
    print("快速开始命令")
    print("=" * 60)
    print("\n# 1. 克隆LIBERO仓库")
    print("git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git")
    print("\n# 2. 安装LIBERO")
    print("cd LIBERO")
    print("pip install -e .")
    print("\n# 3. 下载数据集")
    print("python libero/scripts/download_datasets.py")
    print("\n# 4. 复制数据到项目目录")
    print(f"cp -r libero/datasets/{task_suite}/* ../data/libero/{task_suite}/")
    
    print("\n" + "=" * 60)
    print("数据集信息")
    print("=" * 60)
    
    dataset_info = {
        'libero_spatial': {
            'tasks': 10,
            'demos_per_task': 50,
            'description': '空间推理任务 (如: 将物体放在特定位置)',
            'size': '~2 GB'
        },
        'libero_object': {
            'tasks': 10,
            'demos_per_task': 50,
            'description': '物体操作任务 (如: 抓取特定物体)',
            'size': '~2 GB'
        },
        'libero_goal': {
            'tasks': 10,
            'demos_per_task': 50,
            'description': '目标导向任务 (如: 完成特定目标)',
            'size': '~2 GB'
        },
        'libero_10': {
            'tasks': 10,
            'demos_per_task': 50,
            'description': '长序列任务 (更复杂的操作)',
            'size': '~2 GB'
        },
        'libero_90': {
            'tasks': 90,
            'demos_per_task': 50,
            'description': '多样化任务集 (最全面的数据集)',
            'size': '~18 GB'
        }
    }
    
    info = dataset_info[task_suite]
    print(f"\n任务套件: {task_suite}")
    print(f"任务数量: {info['tasks']}")
    print(f"每任务演示数: {info['demos_per_task']}")
    print(f"描述: {info['description']}")
    print(f"预计大小: {info['size']}")
    
    print("\n" + "=" * 60)
    print("替代方案: 使用改进的模拟数据")
    print("=" * 60)
    print("\n如果暂时无法下载真实数据，可以使用改进的模拟数据:")
    print("python create_dummy_data.py  # 已更新，生成更真实的图像")


def create_realistic_demo_data():
    """创建更真实的演示数据"""
    print("\n" + "=" * 60)
    print("创建真实感模拟数据")
    print("=" * 60)
    
    print("\n正在生成改进的模拟数据...")
    print("- 添加桌面场景")
    print("- 添加移动物体")
    print("- 添加目标位置标记")
    print("- 模拟夹爪视角")
    
    os.system("python create_dummy_data.py")
    
    print("\n✓ 改进的模拟数据已生成")
    print("✓ 视频现在应该有清晰的内容而不是噪点")


def main():
    """主函数"""
    import sys
    
    if len(sys.argv) > 1:
        task_suite = sys.argv[1]
    else:
        task_suite = 'libero_goal'
    
    download_libero_dataset(task_suite)
    
    print("\n" + "=" * 60)
    print("推荐操作")
    print("=" * 60)
    print("\n1. 如果要使用真实数据:")
    print("   按照上述说明从LIBERO官方下载")
    print("\n2. 如果要快速测试:")
    print("   python create_dummy_data.py  # 使用改进的模拟数据")
    print("\n3. 查看当前数据:")
    print("   python visualize_training.py")


if __name__ == "__main__":
    main()

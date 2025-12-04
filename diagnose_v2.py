import sys
import os
import numpy as np
import torch
from connect6.GobangGame import GobangGame as Game
from connect6.pytorch.NNet import NNetWrapper as nn

# 设置打印宽度，方便看棋盘
np.set_printoptions(linewidth=200)

def diagnose_v2():
    print("🚑 正在启动 2.0 版本诊断程序...")
    
    # 1. 加载游戏和模型
    g = Game(19)
    nnet = nn(g)
    model_path = './temp/best.pth.tar'
    
    if not os.path.exists(model_path):
        print(f"❌ 找不到模型文件: {model_path}")
        return

    print(f"📂 加载模型: {model_path}")
    try:
        nnet.load_checkpoint(folder='./temp', filename='best.pth.tar')
    except Exception as e:
        print(f"❌ 模型加载失败，可能架构不匹配: {e}")
        return

    # 2. 构造一个“必死”局面
    # 模拟：黑棋(1)在中间连了4个，如果不堵必死
    # 现在的视角：轮到白棋(-1)下
    board = g.getInitBoard() # 这是一个 2D (19,19) 的空盘
    
    center = 9
    # 黑棋连4子
    board[center][center] = 1
    board[center][center+1] = 1
    board[center][center+2] = 1
    board[center][center+3] = 1
    
    print("\n===========================================")
    print("🧪 测试场景：黑棋四连，白棋必须堵！")
    print("   必救点坐标: (9, 8) 或 (9, 13)")
    print("===========================================")

    # 3. 核心测试：分别测试 Step 1 和 Step 2 的反应
    # 我们手动构造 getCanonicalForm 的输出，看看 AI 对不同步数状态的反应
    
    # 基础棋盘 (Canonical Form: 白棋视角，自己是1，所以要乘以 -1)
    base_board = board * -1 
    
    # === 测试 A: 告诉 AI 这是第 1 手 (Mask 全 0) ===
    mask_step1 = np.zeros((19, 19))
    input_step1 = np.array([base_board, mask_step1]) # (2, 19, 19)
    
    print("\n🧐 【情景 A】 告诉 AI：这是本回合的第 1 手 (刚开始布局)")
    analyze_prediction(nnet, input_step1, "Step 1")

    # === 测试 B: 告诉 AI 这是第 2 手 (Mask 全 1) ===
    mask_step2 = np.ones((19, 19))
    input_step2 = np.array([base_board, mask_step2]) # (2, 19, 19)
    
    print("\n🧐 【情景 B】 告诉 AI：这是本回合的第 2 手 (必须收网/防守)")
    analyze_prediction(nnet, input_step2, "Step 2")

def analyze_prediction(nnet, board_input, tag):
    # 预测
    pi, v = nnet.predict(board_input)
    val = v.item() # 获取数值
    
    # 1. 分析 Value (心态)
    score_color = "🔴" if val > -0.5 else "🟢" # 这种必死局，应该是非常负的分数
    print(f"   [{tag}] 胜率评分 (Value): {val:.4f}  {score_color}")
    if val > -0.2:
        print("      ⚠️ 警告：AI 觉得这局势还行，说明它不知道要输！(负样本没练好)")
    else:
        print("      ✅ 通过：AI 知道局势很危险。")

    # 2. 分析 Policy (策略)
    top_5_idx = np.argsort(pi)[::-1][:5]
    print(f"   [{tag}] 推荐落子 (Top 5):")
    
    targets = [(9, 8), (9, 13)] # 必救点
    found_save = False
    
    for i, idx in enumerate(top_5_idx):
        r, c = idx // 19, idx % 19
        prob = pi[idx]
        is_save = (r, c) in targets
        marker = "✅ 必救!" if is_save else "❌"
        if is_save: found_save = True
        print(f"      {i+1}. ({r}, {c}) 概率: {prob:.4f} {marker}")

    if not found_save:
        print("      💀 完蛋：前5手都没想堵。")

if __name__ == "__main__":
    diagnose_v2()
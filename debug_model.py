import sys
import os
import numpy as np
import torch
from connect6.GobangGame import GobangGame as Game
from connect6.pytorch.NNet import NNetWrapper as nn

# 这是一个手动构造的“死亡测试”
def debug_model():
    print("🚑 正在加载模型进行诊断...")
    g = Game(19)
    nnet = nn(g)
    
    model_path = './temp/thefirstone.pth.tar'
    if not os.path.exists(model_path):
        print(f"❌ 找不到模型 {model_path}，无法诊断")
        return

    nnet.load_checkpoint(folder='./temp', filename='thefirstone.pth.tar')
    
    # === 构造一个局面 ===
    # 模拟：黑棋(1)在中间连了4个，两头都空，如果不堵必死
    # 轮到白棋(-1)下
    board = g.getInitBoard()
    
    # 黑棋连4子 (模拟对手的杀招)
    center = 9
    board[center][center] = 1
    board[center][center+1] = 1
    board[center][center+2] = 1
    board[center][center+3] = 1
    
    # 打印棋盘看看
    print("\n🐛 当前局面 (B=黑, W=白):")
    print("   黑棋已经在中间连了4个 (9,9) 到 (9,12)")
    print("   如果不堵两头 (9,8) 或 (9,13)，黑棋下回合必胜。")
    
    # 构造输入数据
    # 注意：现在轮到白棋下，getCanonicalForm 会翻转棋盘，
    # 所以 AI 看到的应该是 "自己有4个子连着" 还是 "对手有4个子连着"？
    # 这里的 player 是 -1 (白)，getCanonicalForm 会把 board * -1
    # 所以 AI 看到的是：棋盘上有一排 -1 (对手的子)。
    canonical_board = g.getCanonicalForm(board, -1) 
    
    # 预测
    pi, v = nnet.predict(canonical_board)
    
    print(f"\n🧠 AI (白棋) 的判断:")
    print(f"   当前局面的胜率评分 (Value): {v[0]:.4f}")
    print("   (如果接近 -1.0 说明它知道要输了；如果接近 0 或正数，说明它瞎了)")
    
    # 看看 AI 最想下的 5 步棋
    top_5_idx = np.argsort(pi)[::-1][:5]
    print("\n👉 AI 最想下的 5 个点 (Policy):")
    
    targets = [(center, center-1), (center, center+4)] # 必救点
    
    for idx in top_5_idx:
        r, c = idx // 19, idx % 19
        prob = pi[idx]
        is_save = (r, c) in targets
        tag = "✅ 必救点!" if is_save else "❌ 没什么用"
        print(f"   点 ({r}, {c}) : 概率 {prob:.4f} -> {tag}")

if __name__ == "__main__":
    debug_model()
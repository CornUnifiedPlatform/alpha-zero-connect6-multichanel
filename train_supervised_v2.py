import sys
import os
import pickle
import numpy as np
from tqdm import tqdm

sys.path.append(os.getcwd())
from connect6.GobangGame import GobangGame as Game
from connect6.pytorch.NNet import NNetWrapper as nn
from connect6.pytorch.NNet import args as nnet_args

TRAIN_CONFIG = {
    'lr': 0.001,
    'dropout': 0.3,
    'epochs': 10,
    'batch_size': 64, 
    'cuda': True,
    'num_channels': 64 
}

DATA_FILE = "./temp/checkpoint_0.pth.tar"
OUTPUT_FILE = "best.pth.tar" 

def train_supervised():
    print("🔄 初始化...")
    g = Game(19)
    nnet = nn(g)

    for key, value in TRAIN_CONFIG.items():
        nnet_args[key] = value

    if not os.path.exists(DATA_FILE):
        print(f"❌ 找不到 {DATA_FILE}")
        return

    print(f"📂 加载数据: {DATA_FILE} ...")
    with open(DATA_FILE, "rb") as f:
        raw_examples = pickle.load(f)
    
    print(f"📦 样本数: {len(raw_examples)}")
    print("✨ 双通道数据增强中...")
    
    trainExamples = []
    
    for x in tqdm(raw_examples, desc="Processing"):
        board = x[0]
        # 修正读取逻辑
        if np.isscalar(x[2]):
            pi = x[1]
            v = x[2]
        else:
            pi = x[2]
            v = None
        
        # === 核心逻辑 ===
        # 1. 如果已经是 3D (2, 19, 19)，直接用
        if len(board.shape) == 3 and board.shape[0] == 2:
            dual_board = board 
        else:
            # 2. 如果是旧的 2D，现场计算 Mask (逻辑与 GobangGame 保持一致)
            cnt = np.count_nonzero(board)
            if cnt == 0:
                indicator_val = 0
            elif cnt % 2 != 0:
                indicator_val = 0 # Step 1
            else:
                indicator_val = 1 # Step 2
            
            c1 = np.full((19, 19), indicator_val)
            dual_board = np.array([board, c1])

        # 3. 增强
        syms = g.getSymmetries(dual_board, pi)
        
        for b, p in syms:
            val = v if v is not None else 0
            trainExamples.append([b, p, val])
            
    print(f"✅ 准备就绪! 样本数: {len(trainExamples)}")
    nnet.train(trainExamples)
    nnet.save_checkpoint(folder='./temp/', filename=OUTPUT_FILE)
    print("✅ 完成！")

if __name__ == "__main__":
    train_supervised()
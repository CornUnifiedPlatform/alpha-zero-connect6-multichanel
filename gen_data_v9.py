import pickle
import numpy as np
import os
import sys
import time
import traceback
from multiprocessing import Pool, cpu_count

sys.path.append(os.getcwd())
try:
    from connect6.GobangGame import GobangGame as Game
except ImportError:
    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
    from connect6.GobangGame import GobangGame as Game

# === 配置 ===
TOTAL_GAMES = 2000   
OUTPUT_FILE = "checkpoint_0.pth.tar"
FOLDER = "./temp/"
USE_CORES = 8 

class LiteAggressivePlayer:
    def __init__(self, game):
        self.game = game
        self.n = game.n
        self.p_scores = np.zeros((self.n, self.n))
        c = self.n // 2
        for r in range(self.n):
            for col in range(self.n):
                # 位置分：依然保留中间高分，引导后续战斗尽量不跑太偏
                self.p_scores[r][col] = (c - max(abs(r-c), abs(col-c))) * 0.1

    def play(self, board):
        # === 兼容双通道输入 ===
        if len(board.shape) == 3:
            board = board[0]

        rows, cols = np.where(board != 0)
        
        # === 关键修改：第一手随机开局 ===
        if len(rows) == 0:
            # 以前是：return (self.n * self.n) // 2
            # 现在：随机找一个点。为了避免太离谱（比如下在死角），
            # 我们可以限制在中间 15x15 的区域，或者全盘随机。
            # 这里使用全盘随机，让 AI 见识一下世界的险恶。
            return np.random.randint(self.n * self.n)
        
        min_r, max_r = max(0, min(rows)-2), min(self.n, max(rows)+3)
        min_c, max_c = max(0, min(cols)-2), min(self.n, max(cols)+3)
        
        best_a = -1
        best_s = -float('inf')
        candidates = []
        
        # === 作死模式 ===
        is_blunder = (np.random.random() < 0.2)

        for r in range(min_r, max_r):
            for c in range(min_c, max_c):
                if board[r][c] != 0: continue
                a = r * self.n + c
                candidates.append(a)
                
                # A. 绝杀
                next_b, _ = self.game.getNextState(board, 1, a)
                if self.game.getGameEnded(next_b, 1) == 1: return a 
                
                score = 0
                
                # B. 必救
                next_b_opp, _ = self.game.getNextState(board, -1, a)
                if self.game.getGameEnded(next_b_opp, 1) == -1:
                    if not is_blunder:
                        score = 50000 
                
                # C. 评分
                score += self.fast_eval(board, r, c, 1) * 1.2
                score += self.fast_eval(board, r, c, -1) * 0.8
                score += self.p_scores[r][c]
                score += np.random.random() * 2.0 

                if score > best_s:
                    best_s = score
                    best_a = a
        
        if best_a == -1 and len(candidates) > 0:
            return np.random.choice(candidates)
        return best_a

    def fast_eval(self, board, r, c, color):
        score = 0
        directions = [(0,1), (1,0), (1,1), (1,-1)]
        for dr, dc in directions:
            count = 1
            if 0<=r+dr<self.n and 0<=c+dc<self.n and board[r+dr][c+dc]==color:
                count += 1
                if 0<=r+2*dr<self.n and 0<=c+2*dc<self.n and board[r+2*dr][c+2*dc]==color:
                    count += 1
            if 0<=r-dr<self.n and 0<=c-dc<self.n and board[r-dr][c-dc]==color:
                count += 1
                if 0<=r-2*dr<self.n and 0<=c-2*dc<self.n and board[r-2*dr][c-2*dc]==color:
                    count += 1
            if count >= 4: score += 1000
            elif count == 3: score += 100
            elif count == 2: score += 10
        return score

def run_simulation(game_id):
    try:
        np.random.seed(int(time.time() * 1000) % 100000 + game_id)
        game = Game(19)
        player = LiteAggressivePlayer(game)
        
        board = game.getInitBoard()
        curPlayer = 1
        ep_data = []
        step = 0
        
        while True:
            step += 1
            canonical = game.getCanonicalForm(board, curPlayer)
            action = player.play(canonical)
            
            pi = np.zeros(game.getActionSize())
            pi[action] = 1
            ep_data.append([canonical, curPlayer, pi])
            
            board, curPlayer = game.getNextState(board, curPlayer, action)
            r = game.getGameEnded(board, 1)
            
            if r != 0 or step > 100:
                if r != 0 and r != 1e-4:
                    res_data = []
                    for d in ep_data:
                        v = 1 if r == d[1] else -1
                        res_data.append([d[0], d[2], v]) 
                    return (True, res_data, step, None)
                else:
                    return (False, [], step, "Draw")
    except Exception:
        return (False, [], 0, traceback.format_exc())

def main():
    if not os.path.exists(FOLDER): os.makedirs(FOLDER)
    cores = min(USE_CORES, cpu_count())
    print(f"🚀 启用 {cores} 核心生成 {TOTAL_GAMES} 局 (随机开局模式)...")
    
    all_examples = []
    completed = 0
    start_time = time.time()
    
    with Pool(processes=cores) as pool:
        iterator = pool.imap_unordered(run_simulation, range(int(TOTAL_GAMES * 2)))
        for success, data, step, err in iterator:
            if success:
                all_examples.extend(data)
                completed += 1
                elapsed = time.time() - start_time
                rate = completed / elapsed
                print(f"[{completed}/{TOTAL_GAMES}] ✅ 步数:{step} | 速度:{rate:.2f}局/s  ", end="\r")
            
            if completed >= TOTAL_GAMES:
                pool.terminate()
                break
    
    print(f"\n💾 生成完毕！共 {len(all_examples)} 个样本。")
    with open(os.path.join(FOLDER, OUTPUT_FILE), "wb+") as f:
        pickle.dump(all_examples, f)

if __name__ == "__main__":
    main()
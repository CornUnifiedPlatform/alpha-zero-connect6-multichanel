import sys
import os
import tkinter as tk
from tkinter import messagebox
import numpy as np

# === 路径配置 ===
sys.path.append(os.getcwd())
try:
    from connect6.GobangGame import GobangGame as Connect6Game
    from connect6.pytorch.NNet import NNetWrapper as NNet
    from MCTS import MCTS
    from utils import dotdict
except ImportError:
    print("❌ 错误：找不到模块。请确保你在 alpha-zero-general-master-optimised 根目录下运行。")
    sys.exit()

# === 全局配置 ===
BOARD_SIZE = 19
CELL_SIZE = 35
MARGIN = 40
WINDOW_SIZE = CELL_SIZE * (BOARD_SIZE - 1) + 2 * MARGIN

# 模型路径
CHECKPOINT_FOLDER = "./12.4/"
CHECKPOINT_FILE = "alpha-zero-connect6-greedy-trainedABit_temp_checkpoint_95.pth.tar"

# 🧠 MCTS 思考深度：调大这个数字，AI 就会变聪明，但也会变慢
# 建议：
# 100: 极速，稍微有点傻
# 400: 标准，有一定棋力 (推荐)
# 800: 强力，思考较慢
ARGS = dotdict({'numMCTSSims': 100, 'cpuct': 1.0})

class Connect6Battle:
    def __init__(self, master):
        self.master = master
        self.master.title(f"六子棋 AI (思考深度: {ARGS.numMCTSSims})")
        
        # 1. 加载模型
        print(f"正在加载模型: {CHECKPOINT_FILE} ...")
        self.game = Connect6Game(n=BOARD_SIZE)
        self.nnet = NNet(self.game)
        try:
            self.nnet.load_checkpoint(CHECKPOINT_FOLDER, CHECKPOINT_FILE)
            print("✅ 模型加载成功！")
        except Exception as e:
            messagebox.showerror("错误", f"模型加载失败！\n\n{e}")
            sys.exit()

        self.mcts = MCTS(self.game, self.nnet, ARGS)
        self.board = self.game.getInitBoard()
        self.cur_player = 1 # 1:黑(人), -1:白(AI)
        self.game_over = False
        self.is_ai_thinking = False 

        # 2. 界面初始化
        self.canvas = tk.Canvas(master, width=WINDOW_SIZE, height=WINDOW_SIZE + 60, bg="#E3C089")
        self.canvas.pack()
        self.canvas.bind("<Button-1>", self.human_move_handler)
        
        self.info_label = tk.Label(master, text="黑方落子 (1颗)", font=("Microsoft YaHei", 12, "bold"))
        self.info_label.pack(pady=10)

        self.draw_board_lines()
        self.update_display()

    def draw_board_lines(self):
        for i in range(BOARD_SIZE):
            y = MARGIN + i * CELL_SIZE
            self.canvas.create_line(MARGIN, y, WINDOW_SIZE - MARGIN, y)
            self.canvas.create_text(MARGIN - 20, y, text=str(BOARD_SIZE - i))
            x = MARGIN + i * CELL_SIZE
            self.canvas.create_line(x, MARGIN, x, WINDOW_SIZE - MARGIN)
            self.canvas.create_text(x, WINDOW_SIZE - MARGIN + 20, text=chr(ord('A') + i))
        cx, cy = self.coord_to_pixel(9, 9)
        self.canvas.create_oval(cx-3, cy-3, cx+3, cy+3, fill="black")

    def coord_to_pixel(self, gx, gy):
        return MARGIN + gx * CELL_SIZE, MARGIN + gy * CELL_SIZE

    def pixel_to_coord(self, x, y):
        gx = round((x - MARGIN) / CELL_SIZE)
        gy = round((y - MARGIN) / CELL_SIZE)
        if 0 <= gx < BOARD_SIZE and 0 <= gy < BOARD_SIZE: return gx, gy
        return None

    def human_move_handler(self, event):
        if self.game_over or self.cur_player != 1 or self.is_ai_thinking:
            return

        res = self.pixel_to_coord(event.x, event.y)
        if not res: return
        gx, gy = res
        if self.board[gy][gx] != 0: return

        self.execute_step(self.game.n * gy + gx)

    def execute_step(self, action):
        next_board, next_player = self.game.getNextState(self.board, self.cur_player, action)
        
        self.board = next_board
        self.cur_player = next_player
        
        self.update_display()
        
        # 这里的检查不依赖 old_player，直接看盘面谁赢了
        if self.check_game_over(1): return # 检查是不是黑赢
        if self.check_game_over(-1): return # 检查是不是白赢

        # AI 触发逻辑
        if not self.game_over and self.cur_player == -1:
            self.is_ai_thinking = True
            self.info_label.config(text="AI 思考中...", fg="red")
            self.master.update()
            self.master.after(50, self.ai_move) 
        elif not self.game_over and self.cur_player == 1:
            self.is_ai_thinking = False
            self.info_label.config(text="轮到你 (黑方) 落子", fg="black")

    def ai_move(self):
        if self.game_over or self.cur_player != -1: 
            self.is_ai_thinking = False
            return

        canonical_board = self.game.getCanonicalForm(self.board, self.cur_player)
        # temp=0: 也就是 argmax，选概率最高的，不随机
        pi = self.mcts.getActionProb(canonical_board, temp=0)
        action = np.argmax(pi)
        
        self.execute_step(action)
        
        # 递归：如果还是白方回合，继续下
        if not self.game_over and self.cur_player == -1:
             self.master.after(50, self.ai_move)

    def update_display(self):
        self.canvas.delete("piece")
        for y in range(BOARD_SIZE):
            for x in range(BOARD_SIZE):
                piece = self.board[y][x]
                if piece != 0:
                    cx, cy = self.coord_to_pixel(x, y)
                    color = "black" if piece == 1 else "white"
                    self.canvas.create_oval(cx-14, cy-14, cx+14, cy+14, fill=color, outline="black", tags="piece")

    def check_game_over(self, player_to_check):
        # 只要能让 check_game_over 跑通即可
        # getGameEnded 返回: 1(当前视角赢), -1(当前视角输)
        win = self.game.getGameEnded(self.board, player_to_check)
        
        if win == 1:
            self.game_over = True
            winner = "黑方(你)" if player_to_check == 1 else "白方(AI)"
            messagebox.showinfo("游戏结束", f"{winner} 获胜！")
            self.info_label.config(text=f"游戏结束 - {winner} 获胜", fg="blue")
            return True
        return False

if __name__ == "__main__":
    root = tk.Tk()
    Connect6Battle(root)
    root.mainloop()
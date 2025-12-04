from __future__ import print_function
import sys
import numpy as np
# 确保引用路径正确
from .GobangLogic import Board 
from Game import Game

class GobangGame(Game):
    def __init__(self, n=19, nir=6):
        self.n = n
        self.n_in_row = nir

    def getInitBoard(self):
        b = Board(self.n)
        return np.array(b.pieces)

    def getBoardSize(self):
        return (self.n, self.n)

    def getActionSize(self):
        return self.n * self.n + 1

    def getNextState(self, board, player, action):
        # 1. 拆包：处理 MCTS 传入的 3D 或 2D 棋盘
        if len(board.shape) == 3:
            logic_board = np.copy(board[0]) # 取第0层作为棋盘
        else:
            logic_board = np.copy(board)

        # 2. 处理 Pass
        if action == self.n * self.n:
            return (board, -player)
        
        # 3. 执行落子
        b = Board(self.n)
        b.pieces = logic_board
        move = (int(action / self.n), action % self.n)
        b.execute_move(move, player)
        
        # 4. 计算下一手是谁
        pieces_count = np.count_nonzero(b.pieces)
        # 六子棋规则：1, 3, 5... 换人；0, 2, 4... 不换人(还是自己)
        if pieces_count % 2 != 0:
            next_player = -player
        else:
            next_player = player

        # 5. === 重建 3D 返回值 (包含修复后的 Mask 逻辑) ===
        if len(board.shape) == 3:
            # 重新计算 Mask 层
            # 逻辑：
            # count=0 -> 黑开局 -> Step 1 (Mask 0)
            # count=奇数 (1,3,5) -> 刚换人，新人的第1手 -> Step 1 (Mask 0)
            # count=偶数 (2,4,6) -> 没换人，还是我的第2手 -> Step 2 (Mask 1)
            
            if pieces_count == 0:
                indicator_val = 0
            elif pieces_count % 2 != 0:
                indicator_val = 0 # 奇数颗子，说明刚换人，现在是该人的第1手
            else:
                indicator_val = 1 # 偶数颗子(且>0)，说明是该人的第2手
            
            c1 = np.full((self.n, self.n), indicator_val)
            next_state = np.array([b.pieces, c1])
            return (next_state, next_player)
        else:
            return (b.pieces, next_player)

    def getValidMoves(self, board, player):
        # 兼容性：只取棋盘层
        if len(board.shape) == 3:
            logic_board = board[0]
        else:
            logic_board = board

        valids = [0] * self.getActionSize()
        b = Board(self.n)
        b.pieces = np.copy(logic_board)
        legalMoves = b.get_legal_moves(player)
        
        if len(legalMoves) == 0:
            valids[-1] = 1
            return np.array(valids)

        existing_pieces = np.argwhere(logic_board != 0)
        
        if len(existing_pieces) == 0:
            center = self.n // 2
            for x in range(center-1, center+2):
                for y in range(center-1, center+2):
                    valids[self.n * x + y] = 1
            return np.array(valids)

        rows, cols = existing_pieces[:, 0], existing_pieces[:, 1]
        min_r, max_r = max(0, min(rows) - 3), min(self.n, max(rows) + 4)
        min_c, max_c = max(0, min(cols) - 3), min(self.n, max(cols) + 4)

        for x, y in legalMoves:
            if min_r <= x < max_r and min_c <= y < max_c:
                valids[self.n * x + y] = 1
        
        if sum(valids) == 0:
            for x, y in legalMoves:
                valids[self.n * x + y] = 1
                
        return np.array(valids)

    def getGameEnded(self, board, player):
        # 兼容性：只取棋盘层
        if len(board.shape) == 3:
            logic_board = board[0]
        else:
            logic_board = board

        b = Board(self.n)
        b.pieces = np.copy(logic_board)
        n = self.n_in_row

        # 检查是否有人连成 n 子
        for w in range(self.n):
            for h in range(self.n):
                # 检查横向
                if (w in range(self.n - n + 1) and logic_board[w][h] != 0 and
                        len(set(logic_board[i][h] for i in range(w, w + n))) == 1):
                    # === 关键修改 ===
                    # 如果赢家颜色 == 当前视角玩家，返回 +1 (赢)
                    # 如果赢家颜色 != 当前视角玩家，返回 -1 (输)
                    return 1 if logic_board[w][h] == player else -1

                # 检查纵向
                if (h in range(self.n - n + 1) and logic_board[w][h] != 0 and
                        len(set(logic_board[w][j] for j in range(h, h + n))) == 1):
                    return 1 if logic_board[w][h] == player else -1

                # 检查斜向 \
                if (w in range(self.n - n + 1) and h in range(self.n - n + 1) and logic_board[w][h] != 0 and
                        len(set(logic_board[w + k][h + k] for k in range(n))) == 1):
                    return 1 if logic_board[w][h] == player else -1

                # 检查反斜向 /
                if (w in range(self.n - n + 1) and h in range(n - 1, self.n) and logic_board[w][h] != 0 and
                        len(set(logic_board[w + l][h - l] for l in range(n))) == 1):
                    return 1 if logic_board[w][h] == player else -1
        
        if b.has_legal_moves():
            return 0
        return 1e-4 # 平局

    def getCanonicalForm(self, board, player):
        # 1. 处理输入维度
        if len(board.shape) == 3:
            raw_board = board[0]
        else:
            raw_board = board

        # 2. 计算通道 0 (棋盘)
        c0 = player * raw_board
        
        # 3. 计算通道 1 (步数状态) === 核心逻辑修正 ===
        cnt = np.count_nonzero(raw_board)
        
        # 0颗: Step 1
        # 奇数(1,3,5...): Step 1 (刚换人)
        # 偶数(2,4,6...): Step 2 (没换人)
        if cnt == 0:
            indicator_val = 0
        elif cnt % 2 != 0:
            indicator_val = 0
        else:
            indicator_val = 1
            
        c1 = np.full((self.n, self.n), indicator_val)
        
        return np.array([c0, c1])

    def getSymmetries(self, board, pi):
        assert(len(pi) == self.n**2 + 1)
        pi_board = np.reshape(pi[:-1], (self.n, self.n))
        l = []
        for i in range(1, 5):
            for j in [True, False]:
                newB = np.rot90(board, i, axes=(1, 2))
                newPi = np.rot90(pi_board, i)
                if j:
                    newB = np.fliplr(newB)
                    newPi = np.fliplr(newPi)
                l += [(newB, list(newPi.ravel()) + [pi[-1]])]
        return l

    def stringRepresentation(self, board):
        return board.tobytes()
import math
import chess
import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import random
import time
import sys

# TPU support (PyTorch/XLA)
XLA_AVAILABLE = False  # Disable TPU support for this pure NN version

# ============== NEURAL NETWORK ==============
class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        residual = x
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        x += residual
        x = F.relu(x)
        return x

class ChessNet(nn.Module):
    def __init__(self):
        super().__init__()
        # Input: 12 channels (12 piece types)
        self.conv_input = nn.Conv2d(12, 256, kernel_size=3, padding=1)
        self.bn_input = nn.BatchNorm2d(256)
        # 20 residual blocks, each with 2 layers
        self.res_blocks = nn.ModuleList([ResidualBlock(256) for _ in range(20)])
        # Policy head: 8×8×73 = 4672 possible moves (standard AlphaZero-style:
        # 56 queen-move planes + 8 knight planes + 9 underpromotion planes)
        self.fc_policy = nn.Linear(256 * 8 * 8, 8 * 8 * 73)

    def forward(self, x):
        x = F.relu(self.bn_input(self.conv_input(x)))
        for block in self.res_blocks:
            x = block(x)
        x = x.view(-1, 256 * 8 * 8)
        policy_logits = self.fc_policy(x)
        return policy_logits


# ============== BOARD → TENSOR ==============
def state_to_tensor(board: chess.Board) -> torch.Tensor:
    """Convert chess board to 12×8×8 tensor (12 piece plane)"""
    tensor = torch.zeros((12, 8, 8), dtype=torch.float32)
    piece_to_channel = {
        (chess.WHITE, chess.PAWN):   0,
        (chess.WHITE, chess.KNIGHT): 1,
        (chess.WHITE, chess.BISHOP): 2,
        (chess.WHITE, chess.ROOK):   3,
        (chess.WHITE, chess.QUEEN):  4,
        (chess.WHITE, chess.KING):   5,
        (chess.BLACK, chess.PAWN):   6,
        (chess.BLACK, chess.KNIGHT): 7,
        (chess.BLACK, chess.BISHOP): 8,
        (chess.BLACK, chess.ROOK):   9,
        (chess.BLACK, chess.QUEEN):  10,
        (chess.BLACK, chess.KING):   11,
    }
    for sq in range(64):
        piece = board.piece_at(sq)
        if piece:
            row = 7 - chess.square_rank(sq)   # rank 8 at top of tensor
            col = chess.square_file(sq)
            channel = piece_to_channel[(piece.color, piece.piece_type)]
            tensor[channel, row, col] = 1.0

    return tensor


# ============== MOVE ENCODING (8×8×73) ==============
def get_move_plane(move: chess.Move) -> int:
    """Compute the plane index (0-72) for the 8×8×73 policy head.
    Standard AlphaZero encoding:
      - 0-55:  queen/sliding moves (8 directions × 7 distances)
      - 56-63: knight moves (8 possible deltas)
      - 64-72: underpromotions (3 directions × 3 piece types: knight/bishop/rook)
    Queen promotions and normal pawn pushes use the queen-move planes.
    """
    from_rank = chess.square_rank(move.from_square)
    from_file = chess.square_file(move.from_square)
    to_rank = chess.square_rank(move.to_square)
    to_file = chess.square_file(move.to_square)
    dr = to_rank - from_rank
    df = to_file - from_file

    # Underpromotions (planes 64-72)
    if move.promotion is not None and move.promotion != chess.QUEEN:
        if df == -1:
            promo_dir = 0  # left capture
        elif df == 0:
            promo_dir = 1  # straight forward
        elif df == 1:
            promo_dir = 2  # right capture
        else:
            raise ValueError(f"Invalid promotion df={df} for move {move}")
        if move.promotion == chess.KNIGHT:
            promo_type = 0
        elif move.promotion == chess.BISHOP:
            promo_type = 1
        elif move.promotion == chess.ROOK:
            promo_type = 2
        else:
            raise ValueError(f"Invalid underpromotion piece {move.promotion}")
        plane = 64 + (promo_dir * 3) + promo_type
        return plane

    # Knight moves (planes 56-63)
    if (abs(dr) == 1 and abs(df) == 2) or (abs(dr) == 2 and abs(df) == 1):
        knight_directions = [
            (2, 1), (1, 2), (-1, 2), (-2, 1),
            (-2, -1), (-1, -2), (1, -2), (2, -1)
        ]
        try:
            plane = 56 + knight_directions.index((dr, df))
            return plane
        except ValueError:
            raise ValueError(f"Invalid knight delta ({dr},{df}) for move {move}")

    # Queen/sliding moves (planes 0-55), including castling, queen promotions, pawn pushes
    if dr == 0 and df == 0:
        raise ValueError("Zero move")
    step_r = 0 if dr == 0 else (1 if dr > 0 else -1)
    step_f = 0 if df == 0 else (1 if df > 0 else -1)
    queen_directions = [
        (0, 1),   # 0: N
        (1, 1),   # 1: NE
        (1, 0),   # 2: E
        (1, -1),  # 3: SE
        (0, -1),  # 4: S
        (-1, -1), # 5: SW
        (-1, 0),  # 6: W
        (-1, 1)   # 7: NW
    ]
    try:
        dir_idx = queen_directions.index((step_r, step_f))
    except ValueError:
        raise ValueError(f"Invalid queen direction ({step_r},{step_f}) for move {move}")
    dist = max(abs(dr), abs(df))
    if dist < 1 or dist > 7:
        raise ValueError(f"Invalid distance {dist} for move {move}")
    plane = dir_idx * 7 + (dist - 1)
    return plane


def move_to_index(move: chess.Move) -> int:
    """Convert a chess.Move to an index in [0, 4671] (8×8×73)"""
    from_sq = move.from_square
    plane = get_move_plane(move)
    return from_sq * 73 + plane


# ============== MOVE SELECTION (NO SEARCH) ==============
def select_move(board: chess.Board, model: ChessNet, device: torch.device, temperature: float = 1.0):
    """Pure neural network move selection. No minimax, no MCTS, no search at all.
    Uses the new 8×8×73 policy head (all legal moves including underpromotions)."""
    tensor = state_to_tensor(board).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor)               # [1, 4672]

    # All legal moves (underpromotions are now supported)
    legal_moves = []
    legal_indices = []
    for move in list(board.legal_moves):
        legal_moves.append(move)
        legal_indices.append(move_to_index(move))

    if not legal_moves:
        return None

    legal_logits = logits[0][legal_indices]
    probs = F.softmax(legal_logits / temperature, dim=0)

    # Sample from policy (exploration via temperature)
    chosen_idx = torch.multinomial(probs, 1).item()
    return legal_moves[chosen_idx]


# ============== TRAINING TWO NETWORKS (DUEL SELF-PLAY) ==============
def train_two_networks(model_white: ChessNet,
                       model_black: ChessNet,
                       device: torch.device = None,
                       num_epochs=50,
                       lr=0.001):
    """Train two separate networks by letting them play against each other."""
    # Ensure device
    if device is None:
        if XLA_AVAILABLE:
            device = xm.xla_device()
        else:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model_white = model_white.to(device)
    model_black = model_black.to(device)

    opt_white = optim.Adam(model_white.parameters(), lr=lr)
    opt_black = optim.Adam(model_black.parameters(), lr=lr)

    print(f"Duel training on {device} — pure self-play between two nets")
    if XLA_AVAILABLE:
        print("Using TPU (XLA) acceleration")

    for epoch in range(num_epochs):
        start_time = time.time()

        # ============== SELF-PLAY GAME ==============
        board = chess.Board()

        w_states, w_actions_logits, w_moves, w_legal_moves, w_rewards = [], [], [], [], []
        b_states, b_actions_logits, b_moves, b_legal_moves, b_rewards = [], [], [], [], []

        while not board.is_game_over():
            model = model_white if board.turn == chess.WHITE else model_black

            # ============== PURE NN MOVE SELECTION ==============
            tensor = state_to_tensor(board).unsqueeze(0).to(device)

            logits = model(tensor)               # [1, 4672]

            # All legal moves (underpromotions now supported)
            legal_moves = []
            legal_indices = []
            for move in list(board.legal_moves):
                legal_moves.append(move)
                legal_indices.append(move_to_index(move))

            if not legal_moves:
                break

            legal_logits = logits[0][legal_indices]
            probs = F.softmax(legal_logits, dim=0)

            # Sample from policy
            chosen_idx = torch.multinomial(probs, 1).item()
            move = legal_moves[chosen_idx]

            if move is None:
                break

            state_tensor = state_to_tensor(board).unsqueeze(0).to(device)
            # action_idx no longer needed (policy index is now computed on-the-fly)

            if board.turn == chess.WHITE:
                w_states.append(state_tensor)
                w_moves.append(move)
                w_legal_moves.append(list(board.legal_moves))
                w_actions_logits.append(logits)
            else:
                b_states.append(state_tensor)
                b_moves.append(move)
                b_legal_moves.append(list(board.legal_moves))
                b_actions_logits.append(logits)

            board.push(move)

        outcome = board.outcome(claim_draw=True)
        
        if outcome.winner == chess.WHITE:
            result = 1  # White wins
            # Reward per move for each player
            w_rewards = [0.0] * len(w_moves)  # No decay for winner
            b_rewards = [-math.exp(i - len(b_moves) + 1) for i in range(len(b_moves))]  # Exponential decay
        elif outcome.winner == chess.BLACK:
            result = -1 # Black wins
            # Reward per move for each player
            w_rewards = [-math.exp(i - len(w_moves) + 1) for i in range(len(w_moves))]  # Exponential decay
            b_rewards = [0.0] * len(b_moves)  # No decay for winner
        else:
            result = 0  # Draw
            # Reward per move for each player
            w_rewards = [-math.exp(i - len(w_moves) + 1) for i in range(len(w_moves))]  # Exponential decay
            b_rewards = [-math.exp(i - len(b_moves) + 1) for i in range(len(b_moves))]  # Exponential decay

        # Skip if no data
        if not w_states and not b_states:
            print("No games played")
            continue

        # Train White
        if w_states:
            opt_white.zero_grad()
            total_loss_white = 0.0
            for i in range(len(w_rewards)):
                move_rep_prob = 1.0 + w_rewards[i]
                played = w_moves[i]
                legal_list = w_legal_moves[i]
                alt_prob = (1.0 - move_rep_prob) / len(legal_list) if len(legal_list) > 0 else 0.0
                moves_prob_dist = {lm: alt_prob for lm in legal_list}

                if move_rep_prob > 0.0:
                    if played in moves_prob_dist:
                        moves_prob_dist[played] += move_rep_prob
                    else:
                        moves_prob_dist[played] = move_rep_prob

                keys = list(moves_prob_dist.keys())
                probs = list(moves_prob_dist.values())
                selected_move = np.random.choice(keys, p=probs)

                w_loss = F.cross_entropy(w_actions_logits[i][0].unsqueeze(0), torch.tensor([move_to_index(selected_move)], device=device))
                total_loss_white += w_loss.item()

                w_loss.backward()

            opt_white.step()
            w_loss = torch.tensor(total_loss_white / len(w_states))
        else:
            w_loss = torch.tensor(0.0)

        # Train Black
        if b_states:
            opt_black.zero_grad()
            total_loss_black = 0.0
            for i in range(len(b_rewards)):
                move_rep_prob = 1.0 + b_rewards[i]
                played = b_moves[i]
                legal_list = b_legal_moves[i]
                alt_prob = (1.0 - move_rep_prob) / len(legal_list) if len(legal_list) > 0 else 0.0
                moves_prob_dist = {lm: alt_prob for lm in legal_list}

                if move_rep_prob > 0.0:
                    if played in moves_prob_dist:
                        moves_prob_dist[played] += move_rep_prob
                    else:
                        moves_prob_dist[played] = move_rep_prob

                keys = list(moves_prob_dist.keys())
                probs = list(moves_prob_dist.values())
                selected_move = np.random.choice(keys, p=probs)

                b_loss = F.cross_entropy(b_actions_logits[i][0].unsqueeze(0), torch.tensor([move_to_index(selected_move)], device=device))
                total_loss_black += b_loss.item()

                b_loss.backward()

            opt_black.step()
            b_loss = torch.tensor(total_loss_black / len(b_states))
        else:
            b_loss = torch.tensor(0.0)

        elapsed = time.time() - start_time
        print(f"Epoch {epoch+1}/{num_epochs} | "
              f"Result: {result} | "
              f"W-loss: {w_loss.item():.4f} | B-loss: {b_loss.item():.4f} | "
              f"Time: {elapsed:.1f}s")

    print("Duel training finished!")
    return model_white, model_black, device


# ============== PLAY AGAINST THE ENGINE (CONSOLE) ==============
def play_against_engine(model, device):
    board = chess.Board()
    print("\n=== Play against the neural network! ===")
    print("Enter moves in UCI format (e.g. e2e4). Type 'quit' to exit.\n")

    while not board.is_game_over():
        print(board)
        if board.turn == chess.WHITE:
            # Human (White)
            while True:
                uci = input("Your move (UCI): ").strip().lower()
                if uci == "quit":
                    return
                try:
                    move = chess.Move.from_uci(uci)
                    if move in board.legal_moves:
                        board.push(move)
                        break
                    else:
                        print("Illegal move!")
                except:
                    print("Invalid UCI format!")
        else:
            # Engine (Black)
            print("Engine thinking (pure NN, no search)...")
            start = time.time()
            move = select_move(board, model, device, temperature=0.1)  # almost deterministic
            board.push(move)
            print(f"Engine played: {move} ({time.time()-start:.2f}s)")

    outcome = board.outcome()
    if outcome:
        print("Game over!", outcome.result())
    else:
        print("Draw!")


# ============== MAIN ==============
if __name__ == "__main__":
    # Choose device (TPU if available, otherwise GPU/CPU)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Using device: {device}")

    white_model = ChessNet().to(device)
    black_model = ChessNet().to(device)

    save_dir = str(sys.argv[1])

    # If checkpoints exist, load them and continue training
    white_ckpt = f"{save_dir}/chess_nn_policy_white.pth"
    black_ckpt = f"{save_dir}/chess_nn_policy_black.pth"

    if os.path.exists(white_ckpt):
        white_model.load_state_dict(torch.load(white_ckpt, map_location=device))
        print(f"Loaded white model checkpoint from {white_ckpt}")

    if os.path.exists(black_ckpt):
        black_model.load_state_dict(torch.load(black_ckpt, map_location=device))
        print(f"Loaded black model checkpoint from {black_ckpt}")

    # 1. Train both models via self-play duels
    num_epochs = int(sys.argv[2])
    learning_rate = float(sys.argv[3])

    white_model, black_model, device = train_two_networks(
        white_model,
        black_model,
        device=device,
        num_epochs=num_epochs,
        lr=learning_rate
    )

    # 2. Save both models
    torch.save(white_model.state_dict(), white_ckpt)
    torch.save(black_model.state_dict(), black_ckpt)
    print(f"Saved white model to {white_ckpt} and black model to {black_ckpt}")

    # 3. Play against the models
    play_against_engine(black_model, device)

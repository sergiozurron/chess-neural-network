import math

import chess
import os
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import random
import time

# TPU support (PyTorch/XLA)
# try:
#     import torch_xla.core.xla_model as xm
#     XLA_AVAILABLE = True
# except ImportError:
#     xm = None  # type: ignore
#     XLA_AVAILABLE = False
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
        self.res_blocks = nn.ModuleList([ResidualBlock(256) for _ in range(30)])
        # Policy head: 64×64 = 4096 possible from-to squares (promotions forced to queen)
        self.fc_policy = nn.Linear(256 * 8 * 8, 64 * 64)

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


# ============== MOVE SELECTION (NO SEARCH) ==============
def select_move(board: chess.Board, model: ChessNet, device: torch.device, temperature: float = 1.0):
    """Pure neural network move selection. No minimax, no MCTS, no search at all."""
    tensor = state_to_tensor(board).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor)               # [1, 4096]

    # Filter legal moves (queen promotions only for simplicity)
    legal_moves = []
    legal_indices = []
    for move in list(board.legal_moves):
        if move.promotion is not None and move.promotion != chess.QUEEN:
            continue
        from_sq = move.from_square
        to_sq = move.to_square
        idx = from_sq * 64 + to_sq
        legal_moves.append(move)
        legal_indices.append(idx)

    if not legal_moves:
        return None

    legal_logits = logits[0][legal_indices]
    probs = F.softmax(legal_logits / temperature, dim=0)

    # Sample from policy (exploration via temperature)
    chosen_idx = torch.multinomial(probs, 1).item()
    return legal_moves[chosen_idx]

# ============== PLAY ONE DUEL GAME (TWO NETWORKS) ==============
def play_duel_game(model_white: ChessNet,
                   model_black: ChessNet,
                   device: torch.device,
                   temperature: float = 1.0):
    """Play one game between two separate networks.

    Returns:
      - white_states, white_actions, white_rewards
      - black_states, black_actions, black_rewards
      - result: +1 white win, -1 black win, 0 draw
    """
    board = chess.Board()

    white_states, white_actions, white_rewards = [], [], []
    black_states, black_actions, black_rewards = [], [], []

    while not board.is_game_over():
        model = model_white if board.turn == chess.WHITE else model_black
        move = select_move(board, model, device, temperature=temperature)
        if move is None:
            break

        state_tensor = state_to_tensor(board).cpu()
        action_idx = move.from_square * 64 + move.to_square

        if board.turn == chess.WHITE:
            white_states.append(state_tensor)
            white_actions.append(action_idx)
        else:
            black_states.append(state_tensor)
            black_actions.append(action_idx)

        board.push(move)

    outcome = board.outcome(claim_draw=True)
    
    if outcome.winner == chess.WHITE:
        result = 1  # White wins
        # Reward per move for each player
        white_rewards = [math.exp(i - len(white_actions) + 1) for i in range(len(white_actions))]  # Exponential decay
        black_rewards = [-math.exp(i - len(black_actions) + 1) for i in range(len(black_actions))]  # Exponential decay
    elif outcome.winner == chess.BLACK:
        result = -1 # Black wins
        # Reward per move for each player
        white_rewards = [-math.exp(i - len(white_actions) + 1) for i in range(len(white_actions))]  # Exponential decay
        black_rewards = [math.exp(i - len(black_actions) + 1) for i in range(len(black_actions))]  # Exponential decay
    else:
        result = 0  # Draw
        # Reward per move for each player
        white_rewards = [-math.exp(i - len(white_actions) + 1) for i in range(len(white_actions))]  # Exponential decay
        black_rewards = [-math.exp(i - len(black_actions) + 1) for i in range(len(black_actions))]  # Exponential decay
        


    print(board)
    print(f"Game result: {result}")

    return (white_states, white_actions, white_rewards,
            black_states, black_actions, black_rewards,
            result)

# ============== TRAINING TWO NETWORKS (DUEL SELF-PLAY) ==============
def train_two_networks(model_white: ChessNet,
                       model_black: ChessNet,
                       device: torch.device = None,
                       num_epochs=50,
                       games_per_epoch=1,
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

        w_states, w_actions, w_rewards = [], [], []
        b_states, b_actions, b_rewards = [], [], []

        # games_per_epoch deberia ser 1 para evitar partidas repetidas
        for g in range(games_per_epoch):
            (ws, wa, wr,
             bs, ba, br,
             result) = play_duel_game(model_white, model_black, device, temperature=1.2)

            w_states.extend(ws)
            w_actions.extend(wa)
            w_rewards.extend(wr)

            b_states.extend(bs)
            b_actions.extend(ba)
            b_rewards.extend(br)

        # Skip if no data
        if not w_states and not b_states:
            print("No games played")
            continue

        # Train White
        if w_states:
            w_states_batch = torch.stack(w_states).to(device)
            w_actions_batch = torch.tensor(w_actions, dtype=torch.long).to(device)
            w_rewards_batch = torch.tensor(w_rewards, dtype=torch.float32).to(device)

            w_logits = model_white(w_states_batch)
            w_log_probs = F.log_softmax(w_logits, dim=1)
            w_selected_log_probs = w_log_probs[range(len(w_actions_batch)), w_actions_batch]
            w_loss = -(w_rewards_batch * w_selected_log_probs).mean()

            opt_white.zero_grad()
            w_loss.backward()
            if XLA_AVAILABLE:
                xm.optimizer_step(opt_white, barrier=True)
            else:
                opt_white.step()
        else:
            w_loss = torch.tensor(0.0)

        # Train Black
        if b_states:
            b_states_batch = torch.stack(b_states).to(device)
            b_actions_batch = torch.tensor(b_actions, dtype=torch.long).to(device)
            b_rewards_batch = torch.tensor(b_rewards, dtype=torch.float32).to(device)

            b_logits = model_black(b_states_batch)
            b_log_probs = F.log_softmax(b_logits, dim=1)
            b_selected_log_probs = b_log_probs[range(len(b_actions_batch)), b_actions_batch]
            b_loss = -(b_rewards_batch * b_selected_log_probs).mean()

            opt_black.zero_grad()
            b_loss.backward()
            if XLA_AVAILABLE:
                xm.optimizer_step(opt_black, barrier=True)
                xm.mark_step()
            else:
                opt_black.step()
        else:
            b_loss = torch.tensor(0.0)

        elapsed = time.time() - start_time
        print(f"Epoch {epoch+1}/{num_epochs} | "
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

    print(board)
    outcome = board.outcome()
    if outcome:
        print("Game over!", outcome.result())
    else:
        print("Draw!")


# ============== MAIN ==============
if __name__ == "__main__":
    # Choose device (TPU if available, otherwise GPU/CPU)
    if XLA_AVAILABLE:
        device = xm.xla_device()
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Using device: {device}")

    white_model = ChessNet().to(device)
    black_model = ChessNet().to(device)

    # If checkpoints exist, load them and continue training
    white_ckpt = "chess_nn_policy_white.pth"
    black_ckpt = "chess_nn_policy_black.pth"

    if os.path.exists(white_ckpt):
        white_model.load_state_dict(torch.load(white_ckpt, map_location=device))
        print(f"Loaded white model checkpoint from {white_ckpt}")

    if os.path.exists(black_ckpt):
        black_model.load_state_dict(torch.load(black_ckpt, map_location=device))
        print(f"Loaded black model checkpoint from {black_ckpt}")

    # 1. Train both models via self-play duels
    white_model, black_model, device = train_two_networks(
        white_model,
        black_model,
        device=device,
        num_epochs=100,
        games_per_epoch=1,
        lr=0.001,
    )

    # 2. Save both models
    torch.save(white_model.state_dict(), white_ckpt)
    torch.save(black_model.state_dict(), black_ckpt)
    print(f"Saved white model to {white_ckpt} and black model to {black_ckpt}")

    # 3. Play against the models
    play_against_engine(white_model, device)
    play_against_engine(black_model, device)
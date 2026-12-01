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
        # 30 residual blocks, each with 2 layers
        self.res_blocks = nn.ModuleList([ResidualBlock(256) for _ in range(30)])
        # Policy head: output 12x8x8 with convolution
        self.conv_policy = nn.Conv2d(256, 12, kernel_size=1, padding=0)

    def forward(self, x):
        x = F.relu(self.bn_input(self.conv_input(x)))
        for block in self.res_blocks:
            x = block(x)
        policy_logits = self.conv_policy(x)
        return policy_logits


# ============== BOARD → TENSOR ==============
def state_to_tensor(board: chess.Board) -> torch.Tensor:
    """Convert chess board to 12×8×8 tensor (12 piece planes)."""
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

def tensor_to_state(tensor: torch.Tensor) -> chess.Board:
    """Convert 12×8×8 tensor back to chess board."""
    board = chess.Board.empty()
    channel_to_piece = {
        0: (chess.WHITE, chess.PAWN),
        1: (chess.WHITE, chess.KNIGHT),
        2: (chess.WHITE, chess.BISHOP),
        3: (chess.WHITE, chess.ROOK),
        4: (chess.WHITE, chess.QUEEN),
        5: (chess.WHITE, chess.KING),
        6: (chess.BLACK, chess.PAWN),
        7: (chess.BLACK, chess.KNIGHT),
        8: (chess.BLACK, chess.BISHOP),
        9: (chess.BLACK, chess.ROOK),
        10: (chess.BLACK, chess.QUEEN),
        11: (chess.BLACK, chess.KING),
    }
    for channel in range(12):
        for row in range(8):
            for col in range(8):
                if tensor[channel, row, col] > 0.5:
                    color, piece_type = channel_to_piece[channel]
                    piece = chess.Piece(piece_type, color)
                    sq = chess.square(col, 7 - row)
                    board.set_piece_at(sq, piece)

    return board

def move_to_make(board: chess.Board, target_board: chess.Board) -> chess.Move:
    """Given current board and target board, find the move that transforms current to target."""
    for move in board.legal_moves:
        board.push(move)
        if board.board_fen() == target_board.board_fen():
            board.pop()
            return move
        board.pop()
    return None  # No legal move found (should not happen if target is valid)


# ============== MOVE SELECTION (NO SEARCH) ==============
def select_next_board(board: chess.Board, model: ChessNet, device: torch.device, temperature: float = 1.0):
    """Pure neural network move selection. No minimax, no MCTS, no search at all."""
    tensor = state_to_tensor(board).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor)               # [1, 12, 8, 8]

    # Apply softmax across channel dimension to get probabilities per square
    probs = F.softmax(logits / temperature, dim=1)

    return tensor_to_state(probs.cpu().squeeze(0))

# ============== PLAY ONE DUEL GAME (TWO NETWORKS) ==============
def play_duel_game(model_white: ChessNet,
                   model_black: ChessNet,
                   device: torch.device,
                   temperature: float = 1.0):
    """Play one game between two separate networks.

    Returns:
      - white_states, white_actions, white_rewards
      - black_states, black_actions, black_rewards
    """
    board = chess.Board()

    white_states, white_new_states, white_rewards = [], [], []
    black_states, black_actions, black_rewards = [], [], []

    while not board.is_game_over():
        model = model_white if board.turn == chess.WHITE else model_black
        new_board = select_next_board(board, model, device, temperature=temperature)

        state_tensor = state_to_tensor(board).cpu()
        new_state_tensor = state_to_tensor(new_board).cpu()

        if board.turn == chess.WHITE:
            white_states.append(state_tensor)
            white_new_states.append(new_state_tensor)
        else:
            black_states.append(state_tensor)
            black_actions.append(new_state_tensor)

        move = move_to_make(board, new_board)
        
        if move is None:
            white_rewards = [0.0] * (len(white_new_states) - 1) + [-1.0 if board.turn == chess.WHITE else 0.0]  # Penalize for illegal move
            black_rewards = [0.0] * (len(black_actions) - 1) + [-1.0 if board.turn == chess.WHITE else 0.0]
            print(new_board)
            return (white_states, white_new_states, white_rewards,
                    black_states, black_actions, black_rewards)
        
        board.push(move)  # Make the move on the board

    outcome = board.outcome(claim_draw=True)
    
    if outcome.winner == chess.WHITE:
        result = 1  # White wins
        # Reward per move for each player
        white_rewards = [math.exp(i - len(white_new_states) + 1) for i in range(len(white_new_states))]  # Exponential decay
        black_rewards = [-math.exp(i - len(black_actions) + 1) for i in range(len(black_actions))]  # Exponential decay
    elif outcome.winner == chess.BLACK:
        result = -1 # Black wins
        # Reward per move for each player
        white_rewards = [-math.exp(i - len(white_new_states) + 1) for i in range(len(white_new_states))]  # Exponential decay
        black_rewards = [math.exp(i - len(black_actions) + 1) for i in range(len(black_actions))]  # Exponential decay
    else:
        result = 0  # Draw
        # Reward per move for each player
        white_rewards = [-math.exp(i - len(white_new_states) + 1) for i in range(len(white_new_states))]  # Exponential decay
        black_rewards = [-math.exp(i - len(black_actions) + 1) for i in range(len(black_actions))]  # Exponential decay

    print(board)
    print(f"Game result: {result}")

    return (white_states, white_new_states, white_rewards,
            black_states, black_actions, black_rewards)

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
             bs, ba, br) = play_duel_game(model_white, model_black, device, temperature=1.2)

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
            w_new_states_batch = torch.stack(w_actions).to(device)
            w_rewards_batch = torch.tensor(w_rewards, dtype=torch.float32).to(device)

            w_logits = model_white(w_states_batch)  # [batch, 12, 8, 8]
            # Flatten for loss computation
            w_logits_flat = w_logits.view(len(w_new_states_batch), -1)
            w_new_states_flat = w_new_states_batch.view(len(w_new_states_batch), -1)
            
            w_log_probs = F.log_softmax(w_logits_flat, dim=1)
            w_selected_log_probs = (w_log_probs * w_new_states_flat).sum(dim=1)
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
            b_new_states_batch = torch.stack(b_actions).to(device)
            b_rewards_batch = torch.tensor(b_rewards, dtype=torch.float32).to(device)

            b_logits = model_black(b_states_batch)  # [batch, 12, 8, 8]
            # Flatten for loss computation
            b_logits_flat = b_logits.view(len(b_new_states_batch), -1)
            b_new_states_flat = b_new_states_batch.view(len(b_new_states_batch), -1)
            
            b_log_probs = F.log_softmax(b_logits_flat, dim=1)
            b_selected_log_probs = (b_log_probs * b_new_states_flat).sum(dim=1)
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
            move = select_next_board(board, model, device, temperature=0.1)  # almost deterministic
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
    white_ckpt = "neural_chess_b2b/chess_nn_policy_white.pth"
    black_ckpt = "neural_chess_b2b/chess_nn_policy_black.pth"

    if os.path.exists(white_ckpt):
        white_model.load_state_dict(torch.load(white_ckpt, map_location=device))
        print(f"Loaded white model checkpoint from {white_ckpt}")

    if os.path.exists(black_ckpt):
        black_model.load_state_dict(torch.load(black_ckpt, map_location=device))
        print(f"Loaded black model checkpoint from {black_ckpt}")

    # 1. Train both mñodels via self-play duels
    white_model, black_model, device = train_two_networks(
        white_model,
        black_model,
        device=device,
        num_epochs=1000,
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
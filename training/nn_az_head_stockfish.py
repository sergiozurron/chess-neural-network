import argparse
import chess
import os
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import time
from stockfish import Stockfish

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


# ============== STOCKFISH LABELS ==============
def stockfish_best_move(stockfish, board: chess.Board, sf_max_time):
    """Best legal move for the side to move, or None if Stockfish has none."""
    stockfish.set_fen_position(board.fen())
    if sf_max_time is None:
        uci = stockfish.get_best_move()
    else:
        uci = stockfish.get_best_move_time(sf_max_time)
    if not uci:
        return None
    try:
        move = chess.Move.from_uci(uci)
    except ValueError:
        return None
    if move not in board.legal_moves:
        return None
    return move


def greedy_legal_agreement(model, states, target_indices, legal_indices):
    """Fraction of positions where the greedy legal move matches the target.

    Uses eval mode so BatchNorm uses running stats. Leaves the model in eval.
    """
    model.eval()
    matches = 0
    with torch.no_grad():
        logits = model(states)
        for i, legal in enumerate(legal_indices):
            legal_t = torch.tensor(legal, device=logits.device, dtype=torch.long)
            chosen = int(legal_t[torch.argmax(logits[i, legal_t])].item())
            if chosen == target_indices[i]:
                matches += 1
    if not target_indices:
        return 0.0
    return matches / len(target_indices)


def game_result(board: chess.Board):
    """1 if White won, -1 if Black won, 0 for a draw, or 'unfinished'."""
    outcome = board.outcome(claim_draw=True)
    if outcome is None:
        return "unfinished"
    if outcome.winner == chess.WHITE:
        return 1
    if outcome.winner == chess.BLACK:
        return -1
    return 0


# ============== TRAIN ON STOCKFISH MOVES ==============
def train_against_stockfish(model_black: ChessNet,
                       stockfish: Stockfish,
                       device: torch.device,
                       num_epochs=50,
                       lr=0.001,
                       sf_max_time=None):
    """Fit the policy to Stockfish with one game and one Adam step per epoch.

    White plays Stockfish's move. Black plays a sample from the network, so
    later games visit positions the net actually reaches. The cross-entropy
    target at every position is Stockfish's best move for the side to move.
    """
    model_black = model_black.to(device)

    opt_black = optim.Adam(model_black.parameters(), lr=lr)

    print(f"Training on {device} vs Stockfish")
    if XLA_AVAILABLE:
        print("Using TPU (XLA) acceleration")

    for epoch in range(num_epochs):
        start_time = time.time()
        board = chess.Board()
        states = []
        targets = []
        legal_indices = []
        sf_time = 0.0

        # Samples use running BatchNorm stats and do not keep a graph.
        model_black.eval()
        while not board.is_game_over():
            query_start = time.time()
            sf_move = stockfish_best_move(stockfish, board, sf_max_time)
            sf_time += time.time() - query_start
            if sf_move is None:
                break

            states.append(state_to_tensor(board))
            targets.append(move_to_index(sf_move))
            legal_indices.append([move_to_index(m) for m in board.legal_moves])

            if board.turn == chess.WHITE:
                move = sf_move
            else:
                move = select_move(board, model_black, device, temperature=1.0)
                if move is None:
                    break
            board.push(move)

        result = game_result(board)

        if states:
            state_batch = torch.stack(states).to(device)
            agreement = greedy_legal_agreement(
                model_black, state_batch, targets, legal_indices
            )
            target_batch = torch.tensor(targets, dtype=torch.long, device=device)
            model_black.train()
            opt_black.zero_grad()
            logits = model_black(state_batch)
            loss = F.cross_entropy(logits, target_batch)
            loss.backward()
            opt_black.step()
            loss_text = f"{loss.item():.4f}"
            agree_text = f"{agreement:.3f}"
        else:
            loss_text = "n/a"
            agree_text = "n/a"

        elapsed = time.time() - start_time
        print(board)
        print(f"Epoch {epoch+1}/{num_epochs} | "
              f"Result: {result} | "
              f"Fullmoves: {board.fullmove_number} | "
              f"Loss: {loss_text} | "
              f"Agree: {agree_text} | "
              f"SF time: {sf_time:.1f}s | "
              f"Time: {elapsed:.1f}s")

    print("Training finished!")
    return model_black, device


# ============== PLAY AGAINST THE ENGINE (CONSOLE) ==============
def play_against_engine(model, device):
    model.eval()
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
    # Choose device GPU/CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Using device: {device}")

    parser = argparse.ArgumentParser(description="Train a neural network chess engine against Stockfish.")
    parser.add_argument("save_dir", type=str, help="Directory to save model checkpoints")
    parser.add_argument("num_epochs", type=int, help="Number of training epochs")
    parser.add_argument("learning_rate", type=float, help="Learning rate for training")
    parser.add_argument("--sf-max-time", type=int, default=None, help="Maximum time (in miliseconds) for Stockfish to think per move")
    parser.add_argument("--play", action="store_true", help="Play against the trained model after training")
    args = parser.parse_args()

    save_dir = args.save_dir
    num_epochs = args.num_epochs
    learning_rate = args.learning_rate
    sf_max_time = args.sf_max_time
    play_after = args.play

    black_model = ChessNet().to(device)

    # If checkpoints exist, load them and continue training
    black_ckpt = f"{save_dir}/chess_nn_policy_black.pth"

    if os.path.exists(black_ckpt):
        black_model.load_state_dict(torch.load(black_ckpt, map_location=device))
        print(f"Loaded black model checkpoint from {black_ckpt}")

    stockfish = Stockfish(
        path="stockfish-windows-x86-64-universal",
        depth=6,
        parameters={
            "Threads": 4,
            "Hash": 128,
            "Minimum Thinking Time": 0,
            "Move Overhead": 0,
            "Skill Level": 20,
        }
    )

    # 1. Train the black model against Stockfish
    black_model, device = train_against_stockfish(
        black_model,
        stockfish,
        device=device,
        num_epochs=num_epochs,
        lr=learning_rate,
        sf_max_time=sf_max_time,
    )

    # 2. Save model
    torch.save(black_model.state_dict(), black_ckpt)
    print(f"Saved black model to {black_ckpt}")

    # 3. Play against the model
    if play_after:
        play_against_engine(black_model, device)

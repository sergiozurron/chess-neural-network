import argparse
import random
import chess
import os
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import time
from collections import deque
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
        # 12 piece planes + 4 castling planes + 1 en passant plane.
        # The side to move has already been mirrored to White.
        self.conv_input = nn.Conv2d(17, 256, kernel_size=3, padding=1)
        self.bn_input = nn.BatchNorm2d(256)
        # 20 residual blocks, each with 2 layers
        self.res_blocks = nn.ModuleList([ResidualBlock(256) for _ in range(20)])
        # 8×8×73 policy: 56 queen-move planes + 8 knight planes + 9 underpromotions.
        self.conv_policy = nn.Conv2d(256, 73, kernel_size=1)

    def forward(self, x):
        x = F.relu(self.bn_input(self.conv_input(x)))
        for block in self.res_blocks:
            x = block(x)
        # (batch, 73, 8, 8) -> (batch, 8, 8, 73) so index (row * 8 + col) * 73 + plane
        policy = self.conv_policy(x)
        policy = policy.permute(0, 2, 3, 1).reshape(policy.shape[0], 8 * 8 * 73)
        return policy


# ============== BOARD → TENSOR ==============
def state_to_tensor(board: chess.Board) -> torch.Tensor:
    """17×8×8 tensor. The side to move must already be White."""
    tensor = torch.zeros((17, 8, 8), dtype=torch.float32)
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

    castling = (
        board.has_kingside_castling_rights(chess.WHITE),
        board.has_queenside_castling_rights(chess.WHITE),
        board.has_kingside_castling_rights(chess.BLACK),
        board.has_queenside_castling_rights(chess.BLACK),
    )
    for channel, right in enumerate(castling, start=12):
        if right:
            tensor[channel].fill_(1.0)

    if board.ep_square is not None:
        row = 7 - chess.square_rank(board.ep_square)
        col = chess.square_file(board.ep_square)
        tensor[16, row, col] = 1.0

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
    """Index in [0, 4671]. The from-square uses the same row and column as the tensor."""
    plane = get_move_plane(move)
    row = 7 - chess.square_rank(move.from_square)
    col = chess.square_file(move.from_square)
    return (row * 8 + col) * 73 + plane


def mirror_move(move: chess.Move) -> chess.Move:
    """Vertical mirror, matching Board.mirror()."""
    return chess.Move(
        chess.square_mirror(move.from_square),
        chess.square_mirror(move.to_square),
        promotion=move.promotion,
    )


def flip_file_square(square: int) -> int:
    return chess.square(7 - chess.square_file(square), chess.square_rank(square))


def flip_file_move(move: chess.Move) -> chess.Move:
    return chess.Move(
        flip_file_square(move.from_square),
        flip_file_square(move.to_square),
        promotion=move.promotion,
    )


def canonical_board(board: chess.Board) -> chess.Board:
    """Board with the side to move shown as White.

    White-to-move returns the same object. Black-to-move returns a mirrored copy.
    """
    if board.turn == chess.WHITE:
        return board
    mirrored = board.copy(stack=False)
    mirrored.apply_mirror()
    return mirrored


def to_canonical_move(board: chess.Board, move: chess.Move) -> chess.Move:
    if board.turn == chess.WHITE:
        return move
    return mirror_move(move)


def flip_files_tensor(tensor: torch.Tensor) -> torch.Tensor:
    """Mirror files. Kingside and queenside planes swap.

    python-chess drops castling rights when a file mirror moves the king off
    the e-file, so those planes are swapped here instead of read back.
    """
    flipped = tensor.flip(-1).contiguous().clone()
    for a, b in ((12, 13), (14, 15)):
        left = flipped[a].clone()
        flipped[a] = flipped[b]
        flipped[b] = left
    return flipped


def encode_labeled_position(fen: str, uci: str, flip_files: bool):
    """Tensor and policy index for one Stockfish label, mover shown as White."""
    board = chess.Board(fen)
    move = to_canonical_move(board, chess.Move.from_uci(uci))
    tensor = state_to_tensor(canonical_board(board))
    if flip_files:
        tensor = flip_files_tensor(tensor)
        move = flip_file_move(move)
    return tensor, move_to_index(move)


# ============== MOVE SELECTION (NO SEARCH) ==============
def select_move(board: chess.Board, model: ChessNet, device: torch.device, temperature: float = 1.0):
    """Policy sample. No search. The net always sees the mover as White."""
    tensor = state_to_tensor(canonical_board(board)).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor)               # [1, 4672]

    legal_moves = []
    legal_indices = []
    for move in list(board.legal_moves):
        legal_moves.append(move)
        legal_indices.append(move_to_index(to_canonical_move(board, move)))

    if not legal_moves:
        return None

    legal_logits = logits[0][legal_indices]
    probs = F.softmax(legal_logits / temperature, dim=0)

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
def generate_training_game(model, stockfish, device, opening_plies, explore, max_plies, sf_max_time):
    """One game. Every stored label is Stockfish's move, including random plies."""
    board = chess.Board()
    samples = []
    sf_time = 0.0
    opening = random.randint(0, opening_plies) if opening_plies > 0 else 0
    model.eval()
    ply = 0
    while ply < max_plies and not board.is_game_over():
        query_start = time.time()
        sf_move = stockfish_best_move(stockfish, board, sf_max_time)
        sf_time += time.time() - query_start
        if sf_move is None:
            break
        samples.append((board.fen(), sf_move.uci()))
        if ply < opening:
            move = random.choice(list(board.legal_moves))
        elif board.turn == chess.WHITE:
            move = sf_move
        elif random.random() < explore:
            move = random.choice(list(board.legal_moves))
        else:
            move = select_move(board, model, device, temperature=1.0)
            if move is None:
                break
        board.push(move)
        ply += 1
    return samples, board, sf_time


def agreement_on_samples(model, samples, device, chunk):
    """Greedy legal match on these labels. None when there are no samples."""
    if not samples:
        return None
    matched = 0.0
    total = 0
    for start in range(0, len(samples), chunk):
        batch = samples[start:start + chunk]
        states = []
        targets = []
        legal_indices = []
        for fen, uci in batch:
            board = chess.Board(fen)
            move = chess.Move.from_uci(uci)
            states.append(state_to_tensor(canonical_board(board)))
            targets.append(move_to_index(to_canonical_move(board, move)))
            legal_indices.append([
                move_to_index(to_canonical_move(board, legal))
                for legal in board.legal_moves
            ])
        fraction = greedy_legal_agreement(
            model, torch.stack(states).to(device), targets, legal_indices
        )
        matched += fraction * len(batch)
        total += len(batch)
    return matched / total


def replay_updates(model, opt, replay, updates, batch_size, device):
    """Shuffled minibatches from the replay buffer. None when the buffer is empty."""
    if not replay or updates <= 0:
        return None
    model.train()
    total = 0.0
    n = min(batch_size, len(replay))
    for _ in range(updates):
        picked = random.sample(replay, n)
        states = []
        targets = []
        for fen, uci in picked:
            tensor, index = encode_labeled_position(fen, uci, random.random() < 0.5)
            states.append(tensor)
            targets.append(index)
        xb = torch.stack(states).to(device)
        yb = torch.tensor(targets, dtype=torch.long, device=device)
        opt.zero_grad()
        loss = F.cross_entropy(model(xb), yb)
        loss.backward()
        opt.step()
        total += float(loss.item())
    return total / updates


def train_against_stockfish(model_black: ChessNet,
                       stockfish: Stockfish,
                       device: torch.device,
                       num_epochs=50,
                       lr=0.001,
                       sf_max_time=None,
                       games_per_epoch=4,
                       opening_plies=8,
                       explore=0.25,
                       replay_size=65536,
                       batch_size=64,
                       updates_per_epoch=32,
                       max_plies=80,
                       on_epoch_end=None):
    """Fit the policy to Stockfish labels drawn from a replay buffer.

    Each epoch adds a few games. Random opening plies and Black's exploration
    spread the positions. The buffer is reused for many shuffled Adam steps,
    and half of each minibatch is mirrored left-right. The target is always
    Stockfish's best move.
    """
    model_black = model_black.to(device)
    opt_black = optim.Adam(model_black.parameters(), lr=lr)
    replay = deque(maxlen=replay_size)

    print(f"Training on {device} vs Stockfish")
    if XLA_AVAILABLE:
        print("Using TPU (XLA) acceleration")

    for epoch in range(num_epochs):
        start_time = time.time()
        sf_time = 0.0
        new_samples = []
        last_board = chess.Board()
        for _ in range(games_per_epoch):
            samples, last_board, game_sf = generate_training_game(
                model_black, stockfish, device, opening_plies, explore, max_plies, sf_max_time
            )
            sf_time += game_sf
            new_samples.extend(samples)
            replay.extend(samples)

        agreement = agreement_on_samples(model_black, new_samples, device, batch_size)
        mean_loss = replay_updates(
            model_black, opt_black, replay, updates_per_epoch, batch_size, device
        )
        result = game_result(last_board)
        loss_text = "n/a" if mean_loss is None else f"{mean_loss:.4f}"
        agree_text = "n/a" if agreement is None else f"{agreement:.3f}"

        elapsed = time.time() - start_time
        
        print(f"Epoch {epoch+1}/{num_epochs} | "
              f"Result: {result} | "
              f"Fullmoves: {last_board.fullmove_number} | "
              f"Buffer: {len(replay)} | "
              f"Loss: {loss_text} | "
              f"Agree: {agree_text} | "
              f"SF time: {sf_time:.1f}s | "
              f"Time: {elapsed:.1f}s")
        if on_epoch_end is not None:
            on_epoch_end(model_black, epoch)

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
    parser.add_argument("--games-per-epoch", type=int, default=4, help="Games added to the replay buffer each epoch")
    parser.add_argument("--opening-plies", type=int, default=8, help="Maximum random plies at the start of each game")
    parser.add_argument("--explore", type=float, default=0.25, help="Chance Black plays a random legal move after the opening")
    parser.add_argument("--replay-size", type=int, default=65536, help="Labeled positions kept for replay")
    parser.add_argument("--batch-size", type=int, default=64, help="Minibatch size for replay updates")
    parser.add_argument("--updates-per-epoch", type=int, default=32, help="Adam steps on the replay buffer each epoch")
    parser.add_argument("--play", action="store_true", help="Play against the trained model after training")
    args = parser.parse_args()

    save_dir = args.save_dir
    num_epochs = args.num_epochs
    learning_rate = args.learning_rate
    sf_max_time = args.sf_max_time
    play_after = args.play

    black_model = ChessNet().to(device)

    # New head and input planes. The old chess_nn_policy_black.pth does not load.
    black_ckpt = f"{save_dir}/chess_nn_policy_fast.pth"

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
        games_per_epoch=args.games_per_epoch,
        opening_plies=args.opening_plies,
        explore=args.explore,
        replay_size=args.replay_size,
        batch_size=args.batch_size,
        updates_per_epoch=args.updates_per_epoch,
    )

    # 2. Save model
    torch.save(black_model.state_dict(), black_ckpt)
    print(f"Saved black model to {black_ckpt}")

    # 3. Play against the model
    if play_after:
        play_against_engine(black_model, device)

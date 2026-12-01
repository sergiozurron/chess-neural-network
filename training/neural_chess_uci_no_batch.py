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
        x = x + residual          # <<< FIXED: non-inplace addition (prevents version mismatch / anomaly errors)
        x = F.relu(x)
        return x


class ChessNet(nn.Module):
    def __init__(self):
        super().__init__()
        # Input: 12 channels (12 piece types)
        self.conv_input = nn.Conv2d(12, 256, kernel_size=3, padding=1)
        self.bn_input = nn.BatchNorm2d(256)
        # 20 residual blocks, each with 2 layers
        self.res_blocks = nn.ModuleList([ResidualBlock(256) for _ in range(40)])
        # Policy head: 37 outputs for move encoding
        self.fc_policy = nn.Linear(256 * 8 * 8, 37)

    def forward(self, x):
        x = F.relu(self.bn_input(self.conv_input(x)))
        for block in self.res_blocks:
            x = block(x)
        x = x.view(-1, 256 * 8 * 8)
        policy_logits = self.fc_policy(x)
        return policy_logits


# ============== BOARD → TENSOR ==============
def state_to_tensor(board: chess.Board) -> torch.Tensor:
    """Convert chess board to 12×8×8 tensor (12 piece planes)"""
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
            row = 7 - chess.square_rank(sq)
            col = chess.square_file(sq)
            channel = piece_to_channel[(piece.color, piece.piece_type)]
            tensor[channel, row, col] = 1.0

    return tensor


def move_to_idxs(move: chess.Move, device: torch.device) -> tuple:
    """Encode a chess move into a 37-dimensional tensor."""
    from_file = chess.square_file(move.from_square)
    from_rank = chess.square_rank(move.from_square)
    to_file = chess.square_file(move.to_square)
    to_rank = chess.square_rank(move.to_square)

    promotion_map = {
        None: 0,
        chess.QUEEN: 1,
        chess.ROOK: 2,
        chess.BISHOP: 3,
        chess.KNIGHT: 4,
    }
    promotion_idx = promotion_map.get(move.promotion, 0)

    return (from_file, from_rank, to_file, to_rank, promotion_idx)


# ============== MOVE SELECTION (NO SEARCH) ==============
def select_move(board: chess.Board, model: ChessNet, device: torch.device, temperature: float = 1.0):
    """Pure neural network move selection. No minimax, no MCTS, no search at all."""
    tensor = state_to_tensor(board).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor)               # [1, 37]

    # Split logits into components
    from_file_logits = logits[0, 0:8]
    from_rank_logits = logits[0, 8:16]
    to_file_logits = logits[0, 16:24]
    to_rank_logits = logits[0, 24:32]
    promotion_logits = logits[0, 32:37]

    # Use temperature for exploration
    from_file_probs = F.softmax(from_file_logits / temperature, dim=0)
    from_rank_probs = F.softmax(from_rank_logits / temperature, dim=0)
    to_file_probs = F.softmax(to_file_logits / temperature, dim=0)
    to_rank_probs = F.softmax(to_rank_logits / temperature, dim=0)
    promotion_probs = F.softmax(promotion_logits / temperature, dim=0)

    # Sample
    from_file = torch.multinomial(from_file_probs, 1).item()
    from_rank = torch.multinomial(from_rank_probs, 1).item()
    to_file = torch.multinomial(to_file_probs, 1).item()
    to_rank = torch.multinomial(to_rank_probs, 1).item()
    promotion_idx = torch.multinomial(promotion_probs, 1).item()

    promotion_pieces = [None, chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT]
    promotion = promotion_pieces[promotion_idx]

    from_sq = chess.square(from_file, from_rank)
    to_sq = chess.square(to_file, to_rank)
    move = chess.Move(from_sq, to_sq, promotion)

    return move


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
            move = select_move(board, model, device, temperature=0.1)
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
    torch.autograd.set_detect_anomaly(True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    white_model = ChessNet().to(device)
    black_model = ChessNet().to(device)

    white_ckpt = "neural_chess_uci_no_batch/chess_nn_policy_white.pth"
    black_ckpt = "neural_chess_uci_no_batch/chess_nn_policy_black.pth"

    if os.path.exists(white_ckpt):
        white_model.load_state_dict(torch.load(white_ckpt, map_location=device))
        print(f"Loaded white model checkpoint from {white_ckpt}")

    if os.path.exists(black_ckpt):
        black_model.load_state_dict(torch.load(black_ckpt, map_location=device))
        print(f"Loaded black model checkpoint from {black_ckpt}")

    # Training setup
    num_epochs = 500
    learning_rate = 0.0001

    opt_white = optim.Adam(white_model.parameters(), lr=learning_rate)
    opt_black = optim.Adam(black_model.parameters(), lr=learning_rate)

    print(f"Duel training on {device} — pure self-play between two nets")

    for epoch in range(num_epochs):
        start_time = time.time()

        # ============== PLAY ONE DUEL GAME ==============
        board = chess.Board()

        white_states = []
        white_actions_logits = []
        white_moves = []
        white_legal_moves = []
        white_from_file_list = []
        white_from_rank_list = []
        white_to_file_list = []
        white_to_rank_list = []
        white_promotion_idx_list = []

        black_states = []
        black_actions_logits = []
        black_moves = []
        black_legal_moves = []
        black_from_file_list = []
        black_from_rank_list = []
        black_to_file_list = []
        black_to_rank_list = []
        black_promotion_idx_list = []

        game_has_illegal_move = False
        while not board.is_game_over() and not game_has_illegal_move:
            model = white_model if board.turn == chess.WHITE else black_model

            state_tensor = state_to_tensor(board).unsqueeze(0).to(device)
            action_logits = model(state_tensor)

            # Split logits
            from_file_logits = action_logits[0, 0:8]
            from_rank_logits = action_logits[0, 8:16]
            to_file_logits = action_logits[0, 16:24]
            to_rank_logits = action_logits[0, 24:32]
            promotion_logits = action_logits[0, 32:37]

            from_file_probs = F.softmax(from_file_logits, dim=0)
            from_rank_probs = F.softmax(from_rank_logits, dim=0)
            to_file_probs = F.softmax(to_file_logits, dim=0)
            to_rank_probs = F.softmax(to_rank_logits, dim=0)
            promotion_probs = F.softmax(promotion_logits, dim=0)

            from_file = torch.multinomial(from_file_probs, 1).item()
            from_rank = torch.multinomial(from_rank_probs, 1).item()
            to_file = torch.multinomial(to_file_probs, 1).item()
            to_rank = torch.multinomial(to_rank_probs, 1).item()
            promotion_idx = torch.multinomial(promotion_probs, 1).item()

            promotion_pieces = [None, chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT]
            promotion = promotion_pieces[promotion_idx]

            from_sq = chess.square(from_file, from_rank)
            to_sq = chess.square(to_file, to_rank)
            move = chess.Move(from_sq, to_sq, promotion)

            if board.turn == chess.WHITE:
                white_actions_logits.append(action_logits)
                white_states.append(state_tensor)
                white_from_file_list.append(from_file)
                white_from_rank_list.append(from_rank)
                white_to_file_list.append(to_file)
                white_to_rank_list.append(to_rank)
                white_promotion_idx_list.append(promotion_idx)
                white_moves.append(move)
                white_legal_moves.append(list(board.legal_moves))
            else:
                black_actions_logits.append(action_logits)
                black_states.append(state_tensor)
                black_from_file_list.append(from_file)
                black_from_rank_list.append(from_rank)
                black_to_file_list.append(to_file)
                black_to_rank_list.append(to_rank)
                black_promotion_idx_list.append(promotion_idx)
                black_moves.append(move)
                black_legal_moves.append(list(board.legal_moves))

            if move not in board.legal_moves:
                game_has_illegal_move = True
                if board.turn == chess.WHITE:
                    white_rewards = [0.0] * (len(white_actions_logits) - 1) + [-1.0]
                    black_rewards = [0.0] * len(black_actions_logits)
                else:
                    white_rewards = [0.0] * len(white_actions_logits)
                    black_rewards = [0.0] * (len(black_actions_logits) - 1) + [-1.0]
                print(f"Illegal move attempted by {'White' if board.turn == chess.WHITE else 'Black'}: {move} in move {board.fullmove_number}")
            else:
                board.push(move)

        # Determine final rewards
        outcome = board.outcome(claim_draw=True)
        result = 0
        if not game_has_illegal_move:
            if outcome.winner == chess.WHITE:
                result = 1
                white_rewards = [0.0] * len(white_actions_logits)
                black_rewards = [-math.exp(i - len(black_actions_logits) + 1) for i in range(len(black_actions_logits))]
            elif outcome.winner == chess.BLACK:
                result = -1
                white_rewards = [-math.exp(i - len(white_actions_logits) + 1) for i in range(len(white_actions_logits))]
                black_rewards = [0.0] * len(black_actions_logits)
            else:
                white_rewards = [-math.exp(i - len(white_actions_logits) + 1) for i in range(len(white_actions_logits))]
                black_rewards = [-math.exp(i - len(black_actions_logits) + 1) for i in range(len(black_actions_logits))]

        # ===================== TRAINING PHASE (FIXED) ======================
        # === WHITE TRAINING ===
        if white_states:
            opt_white.zero_grad()
            total_loss_white = 0.0
            for i in range(len(white_states)):
                # FIXED: correct probability distribution (sums to 1, works for illegal moves too)
                move_rep_prob = 1.0 + white_rewards[i]
                played = white_moves[i]
                legal_list = white_legal_moves[i]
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

                (ff, fr, tf, tr, p) = move_to_idxs(selected_move, device)

                w_action_logits = white_actions_logits[i][0]

                from_file_logits = w_action_logits[0:8]
                from_rank_logits = w_action_logits[8:16]
                to_file_logits = w_action_logits[16:24]
                to_rank_logits = w_action_logits[24:32]
                promotion_logits = w_action_logits[32:37]

                loss_ff = F.cross_entropy(from_file_logits.unsqueeze(0), torch.tensor([ff], device=device))
                loss_fr = F.cross_entropy(from_rank_logits.unsqueeze(0), torch.tensor([fr], device=device))
                loss_tf = F.cross_entropy(to_file_logits.unsqueeze(0), torch.tensor([tf], device=device))
                loss_tr = F.cross_entropy(to_rank_logits.unsqueeze(0), torch.tensor([tr], device=device))
                loss_p = F.cross_entropy(promotion_logits.unsqueeze(0), torch.tensor([p], device=device))

                loss = loss_ff + loss_fr + loss_tf + loss_tr + loss_p
                total_loss_white += loss.item()

                loss.backward()          # <<< ACCUMULATE gradients (no step yet)

            opt_white.step()             # <<< ONE step per game (after all moves)
            w_loss = torch.tensor(total_loss_white / len(white_states))
        else:
            w_loss = torch.tensor(0.0)

        # === BLACK TRAINING (identical fixes) ===
        if black_states:
            opt_black.zero_grad()
            total_loss_black = 0.0
            for i in range(len(black_states)):
                move_rep_prob = 1.0 + black_rewards[i]
                played = black_moves[i]
                legal_list = black_legal_moves[i]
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

                (ff, fr, tf, tr, p) = move_to_idxs(selected_move, device)

                b_action_logits = black_actions_logits[i][0]

                from_file_logits = b_action_logits[0:8]
                from_rank_logits = b_action_logits[8:16]
                to_file_logits = b_action_logits[16:24]
                to_rank_logits = b_action_logits[24:32]
                promotion_logits = b_action_logits[32:37]

                loss_ff = F.cross_entropy(from_file_logits.unsqueeze(0), torch.tensor([ff], device=device))
                loss_fr = F.cross_entropy(from_rank_logits.unsqueeze(0), torch.tensor([fr], device=device))
                loss_tf = F.cross_entropy(to_file_logits.unsqueeze(0), torch.tensor([tf], device=device))
                loss_tr = F.cross_entropy(to_rank_logits.unsqueeze(0), torch.tensor([tr], device=device))
                loss_p = F.cross_entropy(promotion_logits.unsqueeze(0), torch.tensor([p], device=device))

                loss = loss_ff + loss_fr + loss_tf + loss_tr + loss_p
                total_loss_black += loss.item()

                loss.backward()

            opt_black.step()
            b_loss = torch.tensor(total_loss_black / len(black_states))
        else:
            b_loss = torch.tensor(0.0)

        elapsed = time.time() - start_time
        print(f"Epoch {epoch+1}/{num_epochs} | "
              f"Result: {result} | "
              f"W-loss: {w_loss.item():.4f} | B-loss: {b_loss.item():.4f} | "
              f"Time: {elapsed:.1f}s")

    print("Duel training finished!")

    # Save models
    os.makedirs(os.path.dirname(white_ckpt), exist_ok=True)
    torch.save(white_model.state_dict(), white_ckpt)
    torch.save(black_model.state_dict(), black_ckpt)
    print(f"Saved white model to {white_ckpt} and black model to {black_ckpt}")

    # Play against the model
    play_against_engine(black_model, device)
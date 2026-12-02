"""Train the Stockfish policy net and store the checkpoint in Cloud Storage.

save_dir is a gs://bucket/prefix URI. The object is
<prefix>/chess_nn_policy_fast.pth. Credentials are Application Default
Credentials: the VM service account, or gcloud auth application-default login.
"""
import argparse
import io
import sys
from pathlib import Path

import torch
from google.cloud import storage
from stockfish import Stockfish

_TRAINING_DIR = Path(__file__).resolve().parent
if str(_TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(_TRAINING_DIR))

import nn_az_head_stockfish as trainer

CHECKPOINT_NAME = "chess_nn_policy_fast.pth"


def parse_gcs_uri(uri: str):
    """Return (bucket, object name) for the checkpoint under a gs:// prefix."""
    if not isinstance(uri, str) or not uri.startswith("gs://"):
        raise ValueError(f"Checkpoint path must start with gs://, got {uri!r}")
    rest = uri[len("gs://"):]
    bucket, _, prefix = rest.partition("/")
    if not bucket:
        raise ValueError(f"Checkpoint path is missing a bucket name: {uri!r}")
    prefix = prefix.strip("/")
    object_name = f"{prefix}/{CHECKPOINT_NAME}" if prefix else CHECKPOINT_NAME
    return bucket, object_name


def checkpoint_uri(save_dir: str) -> str:
    bucket, object_name = parse_gcs_uri(save_dir)
    return f"gs://{bucket}/{object_name}"


def _blob(save_dir: str, client):
    bucket_name, object_name = parse_gcs_uri(save_dir)
    return client.bucket(bucket_name).blob(object_name)


def load_checkpoint(save_dir: str, device, client):
    """State dict from Cloud Storage, or None when the object is absent."""
    blob = _blob(save_dir, client)
    if not blob.exists():
        return None
    return torch.load(io.BytesIO(blob.download_as_bytes()), map_location=device)


def save_checkpoint(state_dict, save_dir: str, client):
    """Upload a state dict to the checkpoint object for save_dir."""
    buf = io.BytesIO()
    torch.save(state_dict, buf)
    buf.seek(0)
    _blob(save_dir, client).upload_from_file(buf, content_type="application/octet-stream")


def main(argv=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    parser = argparse.ArgumentParser(
        description="Train a neural network chess engine against Stockfish. "
        "The checkpoint is read and written in Google Cloud Storage."
    )
    parser.add_argument("save_dir", type=str, help="gs://bucket/prefix for the checkpoint")
    parser.add_argument("num_epochs", type=int, help="Number of training epochs")
    parser.add_argument("learning_rate", type=float, help="Learning rate for training")
    parser.add_argument("--sf-max-time", type=int, default=None, help="Maximum time (in miliseconds) for Stockfish to think per move")
    parser.add_argument("--games-per-epoch", type=int, default=4, help="Games added to the replay buffer each epoch")
    parser.add_argument("--opening-plies", type=int, default=8, help="Maximum random plies at the start of each game")
    parser.add_argument("--explore", type=float, default=0.25, help="Chance Black plays a random legal move after the opening")
    parser.add_argument("--replay-size", type=int, default=65536, help="Labeled positions kept for replay")
    parser.add_argument("--batch-size", type=int, default=64, help="Minibatch size for replay updates")
    parser.add_argument("--updates-per-epoch", type=int, default=32, help="Adam steps on the replay buffer each epoch")
    parser.add_argument("--stockfish-path", type=str, default="stockfish-windows-x86-64-universal", help="Path to the Stockfish binary")
    parser.add_argument("--play", action="store_true", help="Play against the trained model after training")
    args = parser.parse_args(argv)

    # Fail before Stockfish starts when the URI is not gs://.
    ckpt_uri = checkpoint_uri(args.save_dir)
    client = storage.Client()

    black_model = trainer.ChessNet().to(device)
    state = load_checkpoint(args.save_dir, device, client)
    if state is not None:
        black_model.load_state_dict(state)
        print(f"Loaded black model checkpoint from {ckpt_uri}")

    def on_epoch_end(model, epoch):
        save_checkpoint(model.state_dict(), args.save_dir, client)
        print(f"Saved epoch {epoch + 1} to {ckpt_uri}")

    stockfish = Stockfish(
        path=args.stockfish_path,
        depth=6,
        parameters={
            "Threads": 4,
            "Hash": 128,
            "Minimum Thinking Time": 0,
            "Move Overhead": 0,
            "Skill Level": 20,
        }
    )

    black_model, device = trainer.train_against_stockfish(
        black_model,
        stockfish,
        device=device,
        num_epochs=args.num_epochs,
        lr=args.learning_rate,
        sf_max_time=args.sf_max_time,
        games_per_epoch=args.games_per_epoch,
        opening_plies=args.opening_plies,
        explore=args.explore,
        replay_size=args.replay_size,
        batch_size=args.batch_size,
        updates_per_epoch=args.updates_per_epoch,
        on_epoch_end=on_epoch_end,
    )

    save_checkpoint(black_model.state_dict(), args.save_dir, client)
    print(f"Saved black model to {ckpt_uri}")

    if args.play:
        trainer.play_against_engine(black_model, device)


if __name__ == "__main__":
    main()

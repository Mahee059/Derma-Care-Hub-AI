"""
Training script for the multi-label skin condition classifier.

Usage:
    cd AI-Service
    python -m training.train

Expects:
    data/labels.csv   - CSV with columns: image,acne,pigmentation,dryness,wrinkles
    data/images/       - Directory with training images
"""

import os
import sys
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import logging

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.model.architecture import SkinConditionModel
from app.preprocessing.transforms import get_training_transform, get_inference_transform
from training.dataset import SkinConditionDataset
from training.evaluate import evaluate_model

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# ──────────────── Configuration ────────────────
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
CSV_PATH = os.path.join(DATA_DIR, "labels.csv")
IMAGES_DIR = os.path.join(DATA_DIR, "images")
SAVE_DIR = os.path.join(os.path.dirname(__file__), "..", "models")

LABEL_COLUMNS = [
    "atopic_dermatitis",
    "basal_cell_carcinoma",
    "benign_keratosis",
    "fungal_infections",
    "melanocytic_nevi",
    "melanoma",
    "psoriasis",
    "seborrheic_keratoses",
    "warts_viral",
]
NUM_CONDITIONS = len(LABEL_COLUMNS)

# Hyperparameters
BATCH_SIZE = 16
NUM_EPOCHS = 15
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
TRAIN_SPLIT = 0.8
NUM_WORKERS = 0  # 0 for Windows CPU compatibility
EARLY_STOPPING_PATIENCE = 5


def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Training on: {device}")

    # ── Dataset ──
    train_transform = get_training_transform()
    val_transform = get_inference_transform()

    full_dataset = SkinConditionDataset(
        csv_path=CSV_PATH,
        images_dir=IMAGES_DIR,
        label_columns=LABEL_COLUMNS,
        transform=train_transform,
    )

    # Split into train/val
    train_size = int(TRAIN_SPLIT * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

    # Override val transform (random_split shares the transform ref)
    val_dataset.dataset = SkinConditionDataset(
        csv_path=CSV_PATH,
        images_dir=IMAGES_DIR,
        label_columns=LABEL_COLUMNS,
        transform=val_transform,
    )

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=True,
    )

    logger.info(f"Dataset: {len(full_dataset)} total, {train_size} train, {val_size} val")

    # ── Model ──
    model = SkinConditionModel(num_conditions=NUM_CONDITIONS, pretrained=True).to(device)

    # Freeze backbone initially, fine-tune classifier head
    for param in model.backbone.features.parameters():
        param.requires_grad = False

    # ── Loss with class balancing ──
    pos_weights = full_dataset.get_pos_weights().to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weights)

    # ── Optimizer ──
    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)

    # ── Training Loop ──
    best_val_loss = float("inf")
    patience_counter = 0
    unfreeze_epoch = 5  # Unfreeze backbone after N epochs

    os.makedirs(SAVE_DIR, exist_ok=True)

    for epoch in range(NUM_EPOCHS):
        # Unfreeze backbone for full fine-tuning
        if epoch == unfreeze_epoch:
            logger.info("Unfreezing backbone for full fine-tuning")
            for param in model.backbone.features.parameters():
                param.requires_grad = True
            optimizer = AdamW(
                model.parameters(),
                lr=LEARNING_RATE * 0.1,  # Lower LR for backbone
                weight_decay=WEIGHT_DECAY,
            )
            scheduler = CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS - epoch)

        # ── Train phase ──
        model.train()
        train_loss = 0.0
        num_batches = len(train_loader)

        for batch_idx, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_loss += loss.item()

            # Progress logging every 50 batches
            if (batch_idx + 1) % 50 == 0 or (batch_idx + 1) == num_batches:
                logger.info(
                    f"  Epoch {epoch + 1} | Batch {batch_idx + 1}/{num_batches} | "
                    f"Loss: {loss.item():.4f}"
                )

        train_loss /= len(train_loader)

        # ── Validation phase ──
        model.eval()
        val_loss = 0.0
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                logits = model(images)
                loss = criterion(logits, labels)
                val_loss += loss.item()

                probs = torch.sigmoid(logits)
                all_preds.append(probs.cpu())
                all_labels.append(labels.cpu())

        val_loss /= len(val_loader)
        scheduler.step()

        # ── Metrics ──
        all_preds = torch.cat(all_preds).numpy()
        all_labels = torch.cat(all_labels).numpy()
        metrics = evaluate_model(all_preds, all_labels, LABEL_COLUMNS)

        logger.info(
            f"Epoch {epoch + 1}/{NUM_EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"F1 Macro: {metrics['f1_macro']:.4f}"
        )

        # ── Checkpointing ──
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            save_path = os.path.join(SAVE_DIR, "skin_model.pth")
            torch.save(model.state_dict(), save_path)
            logger.info(f"Saved best model (val_loss={val_loss:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= EARLY_STOPPING_PATIENCE:
                logger.info(f"Early stopping at epoch {epoch + 1}")
                break

    logger.info("Training complete!")
    logger.info(f"Best validation loss: {best_val_loss:.4f}")


if __name__ == "__main__":
    train()

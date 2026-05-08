import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from torch.utils.data import DataLoader
from data_loader import DUTSDataset
from sod_model import UNetSOD


MODEL_PATH   = "checkpoints/model_epoch_20.pth"
IMAGE_DIR    = "DUTS/DUTS-TE/DUTS-TE-Image"
MASK_DIR     = "DUTS/DUTS-TE/DUTS-TE-Mask"
IMAGE_SIZE   = 224
BATCH_SIZE   = 16
THRESHOLD    = 0.5
NUM_SAMPLES  = 8
OUTPUT_DIR   = "outputs"


def compute_metrics(preds, masks, threshold=0.5):
    preds_bin = (preds > threshold).float()
    masks_bin = (masks > threshold).float()

    TP = (preds_bin * masks_bin).sum()
    TN = ((1 - preds_bin) * (1 - masks_bin)).sum()
    FP = (preds_bin * (1 - masks_bin)).sum()
    FN = ((1 - preds_bin) * masks_bin).sum()

    precision = TP / (TP + FP + 1e-8)
    recall    = TP / (TP + FN + 1e-8)
    f1        = 2 * precision * recall / (precision + recall + 1e-8)
    iou       = TP / (TP + FP + FN + 1e-8)
    accuracy  = (TP + TN) / (TP + TN + FP + FN + 1e-8)
    mae       = torch.abs(preds - masks).mean()

    return {
        "MAE"       : mae.item(),
        "Precision" : precision.item(),
        "Recall"    : recall.item(),
        "F1-Score"  : f1.item(),
        "IoU"       : iou.item(),
        "Accuracy"  : accuracy.item(),
    }


def save_visual_grid(images, masks, preds, save_path, num_samples=8):
    n = min(num_samples, images.shape[0])
    fig = plt.figure(figsize=(16, n * 3.5))
    fig.patch.set_facecolor("#0f0f0f")

    col_titles = ["Input Image", "Ground Truth", "Predicted Mask", "Overlay"]

    gs = gridspec.GridSpec(
        n + 1, 4,
        figure=fig,
        hspace=0.05,
        wspace=0.05,
        top=0.93,
        bottom=0.02,
        left=0.02,
        right=0.98
    )

    for col_idx, title in enumerate(col_titles):
        ax = fig.add_subplot(gs[0, col_idx])
        ax.text(
            0.5, 0.5, title,
            ha="center", va="center",
            fontsize=13, fontweight="bold",
            color="white", fontfamily="monospace"
        )
        ax.set_facecolor("#0f0f0f")
        ax.axis("off")

    for i in range(n):
        img = images[i].cpu().numpy().transpose(1, 2, 0)
        img = np.clip(
            img * np.array([0.229, 0.224, 0.225]) +
            np.array([0.485, 0.456, 0.406]),
            0, 1
        )

        gt   = masks[i].cpu().numpy().squeeze()
        pred = (preds[i].cpu().numpy().squeeze() > THRESHOLD).astype(np.float32)

        overlay     = img.copy()
        pred_color  = np.zeros_like(img)
        pred_color[..., 0] = pred
        overlay     = np.clip(img * 0.6 + pred_color * 0.4, 0, 1)

        panels = [img, gt, pred, overlay]
        cmaps  = [None, "gray", "gray", None]

        for col_idx, (panel, cmap) in enumerate(zip(panels, cmaps)):
            ax = fig.add_subplot(gs[i + 1, col_idx])
            ax.imshow(panel, cmap=cmap, vmin=0, vmax=1)
            ax.axis("off")
            for spine in ax.spines.values():
                spine.set_visible(False)

    fig.suptitle(
        "Saliency Object Detection — Sample Predictions",
        fontsize=15, fontweight="bold",
        color="white", fontfamily="monospace", y=0.97
    )

    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Visual grid saved to: {save_path}")


def save_metrics_chart(metrics, save_path):
    labels = list(metrics.keys())
    values = list(metrics.values())

    fig, ax = plt.subplots(figsize=(9, 5))
    fig.patch.set_facecolor("#0f0f0f")
    ax.set_facecolor("#1a1a1a")

    colors = ["#e05c5c", "#5c9de0", "#5ce09a", "#e0c75c", "#c75ce0", "#5ce0d4"]
    bars   = ax.bar(labels, values, color=colors, width=0.55, zorder=3)

    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.015,
            f"{val:.4f}",
            ha="center", va="bottom",
            fontsize=11, fontweight="bold",
            color="white", fontfamily="monospace"
        )

    ax.set_ylim(0, 1.15)
    ax.set_title(
        "Evaluation Metrics — DUTS-TE",
        fontsize=14, fontweight="bold",
        color="white", pad=12, fontfamily="monospace"
    )
    ax.tick_params(colors="white", labelsize=11)
    ax.spines[:].set_color("#333333")
    ax.yaxis.label.set_color("white")
    ax.grid(axis="y", color="#333333", linestyle="--", linewidth=0.7, zorder=0)

    for label in ax.get_xticklabels():
        label.set_color("white")
        label.set_fontfamily("monospace")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Metrics chart saved to: {save_path}")


if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluating on: {device}\n")

    test_dataset = DUTSDataset(
        image_dir=IMAGE_DIR,
        mask_dir=MASK_DIR,
        image_size=IMAGE_SIZE
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0     
    )

    model = UNetSOD().to(device)
    model.load_state_dict(
        torch.load(MODEL_PATH, map_location=device, weights_only=True)
    )
    model.eval()
    print(f"Model loaded from  : {MODEL_PATH}")
    print(f"Test samples total : {len(test_dataset)}\n")

    all_preds  = []
    all_masks  = []
    all_images = []

    with torch.no_grad():
        for images, masks in test_loader:
            images  = images.to(device)
            masks   = masks.to(device)
            outputs = model(images)
            all_images.append(images.cpu())
            all_preds.append(outputs.cpu())
            all_masks.append(masks.cpu())

    all_images = torch.cat(all_images, dim=0)
    all_preds  = torch.cat(all_preds,  dim=0)
    all_masks  = torch.cat(all_masks,  dim=0)

    metrics = compute_metrics(all_preds, all_masks, threshold=THRESHOLD)

    print("Evaluation Results:")
    print(f"MAE       : {metrics['MAE']:.4f}")
    print(f"Precision : {metrics['Precision']:.4f}")
    print(f"Recall    : {metrics['Recall']:.4f}")
    print(f"F1-Score  : {metrics['F1-Score']:.4f}")
    print(f"IoU       : {metrics['IoU']:.4f}")
    print(f"Accuracy  : {metrics['Accuracy']:.4f}")

    save_visual_grid(
        all_images, all_masks, all_preds,
        save_path=os.path.join(OUTPUT_DIR, "sample_predictions.png"),
        num_samples=NUM_SAMPLES
    )
    save_metrics_chart(
        metrics,
        save_path=os.path.join(OUTPUT_DIR, "metrics_chart.png")
    )

    print("\nDone! Check the outputs/ folder for your visualizations.")

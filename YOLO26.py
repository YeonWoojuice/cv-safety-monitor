import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ultralytics import YOLO


def plot_training_history(csv_path: str, save_path: str) -> None:
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]

    epochs = df["epoch"]
    p = df["metrics/precision(B)"]
    r = df["metrics/recall(B)"]
    f1 = (2 * p * r) / (p + r + 1e-12)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("YOLO26m Fine-Tuning Training & Validation Metrics", fontsize=15, fontweight="bold")

    axes[0, 0].plot(epochs, df["train/box_loss"], label="Train Box Loss", linewidth=2)
    axes[0, 0].plot(epochs, df["val/box_loss"], label="Val Box Loss", linewidth=2)
    axes[0, 0].set_title("Bounding Box Loss")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Loss")
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend()

    axes[0, 1].plot(epochs, df["train/cls_loss"], label="Train Cls Loss", linewidth=2)
    axes[0, 1].plot(epochs, df["val/cls_loss"], label="Val Cls Loss", linewidth=2)
    axes[0, 1].set_title("Classification Loss")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("Loss")
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend()

    axes[1, 0].plot(epochs, p, label="Precision", linewidth=1.8)
    axes[1, 0].plot(epochs, r, label="Recall", linewidth=1.8)
    axes[1, 0].plot(epochs, f1, label="F1-Score", linewidth=2.2, linestyle="--")
    axes[1, 0].set_title("Precision / Recall / F1-Score")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("Score")
    axes[1, 0].set_ylim(0, 1.05)
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend()

    axes[1, 1].plot(epochs, df["metrics/mAP50(B)"], label="mAP@0.5", linewidth=2)
    axes[1, 1].plot(epochs, df["metrics/mAP50-95(B)"], label="mAP@0.5:0.95", linewidth=2)
    axes[1, 1].set_title("Mean Average Precision (mAP)")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].set_ylabel("mAP")
    axes[1, 1].set_ylim(0, 1.05)
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend()

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(save_path, dpi=300)
    plt.close(fig)


def main() -> None:
    data_yaml = "D:/YOLO/yolo_data/dataset.yaml"
    project_dir = "D:/YOLO"
    run_name = "yolo26m"

    assert os.path.exists(data_yaml), f"dataset.yaml을 찾을 수 없습니다: {data_yaml}"

    model = YOLO("yolo26m.pt")
    # model = YOLO("D:/YOLO/yolo_best/yolo26m/weights/best.pt")
    train_results = model.train(
        data=data_yaml,
        epochs=10,
        patience=5,
        imgsz=640,
        batch=32,
        cache="disk",
        nbs=64,
        device=0,
        workers=6,
        project=project_dir,
        name=run_name,
        exist_ok=True,
        pretrained=True,
        optimizer="MuSGD",
        lr0=0.0005,
        lrf=0.05,
        cos_lr=True,
        warmup_epochs=0.5,
        weight_decay=0.0005,
        box=8.5,
        cls=0.5,
        amp=True,
        # 데이터 증강
        hsv_h=0.01,
        hsv_s=0.4,
        hsv_v=0.3,
        degrees=0.0,
        translate=0.05,
        scale=0.3,
        shear=0.0,
        flipud=0.0,
        fliplr=0.5,
        mosaic=0.0, # 이미지 여러개를 붙여서 처리
        close_mosaic=10,
        mixup=0.0,
        seed=42,
        plots=True,
    )

    save_dir = str(train_results.save_dir)
    results_csv = os.path.join(save_dir, "results.csv")
    if os.path.exists(results_csv):
        plot_training_history(results_csv, os.path.join(save_dir, "training_metrics_curve.png"))

    best_weight = os.path.join(save_dir, "weights", "best.pt")
    print(f"\n학습 완료. 최적 가중치 경로: {best_weight}")


if __name__ == "__main__":
    main()
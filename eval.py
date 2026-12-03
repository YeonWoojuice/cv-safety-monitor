import argparse
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ultralytics import YOLO


def plot_final_summary(
    class_names: list[str],
    precision: np.ndarray,
    recall: np.ndarray,
    f1: np.ndarray,
    ap50: np.ndarray,
    det_acc: np.ndarray,
    overall_metrics: dict[str, float],
    eval_conf: float,
    save_path: str,
) -> None:
    x = np.arange(len(class_names))
    width = 0.16

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(x - 2 * width, precision, width, label="Precision")
    ax.bar(x - width, recall, width, label="Recall")
    ax.bar(x, f1, width, label="F1-Score")
    ax.bar(x + width, ap50, width, label="AP@0.5")
    ax.bar(x + 2 * width, det_acc, width, label="Detection Accuracy")

    ax.set_xticks(x)
    ax.set_xticklabels(class_names, fontsize=11, fontweight="bold")
    ax.set_ylim(0, 1.14)
    ax.set_ylabel("Score")
    ax.set_title(
        f"YOLO26m Validation Performance (conf={eval_conf:.3f}) | "
        f"Det-Acc: {overall_metrics['det_accuracy']:.4f} | "
        f"Macro F1: {overall_metrics['macro_f1']:.4f} | "
        f"mAP@0.5: {overall_metrics['map50']:.4f}",
        fontsize=11.5,
        fontweight="bold",
    )
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper right")

    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8, padding=2)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close(fig)


def evaluate_model(
    weights_path: str,
    data_yaml: str,
    output_dir: str,
    split: str = "val",
    imgsz: int = 640,
    batch: int = 32,
    iou: float = 0.6,
    conf_thres: float | None = None,
    device: str = "0",
) -> dict:
    assert os.path.exists(weights_path), f"가중치 파일을 찾을 수 없습니다: {weights_path}"
    assert os.path.exists(data_yaml), f"dataset.yaml을 찾을 수 없습니다: {data_yaml}"
    os.makedirs(output_dir, exist_ok=True)

    model = YOLO(weights_path)
    class_names = [model.names[i] for i in sorted(model.names.keys())]
    nc = len(class_names)

    # [Pass 1] 전체 PR 곡선 기반 mAP 산출 및 최적 F1 신뢰도 임계값 탐색 (conf=0.001)
    pr_results = model.val(
        data=data_yaml,
        split=split,
        imgsz=imgsz,
        batch=batch,
        conf=0.001,
        iou=iou,
        device=device,
        project=output_dir,
        name="pass1_pr_curve",
        exist_ok=True,
        plots=True,
        verbose=False,
    )

    ap50_cls = np.asarray(pr_results.box.ap50, dtype=float)
    ap_cls = np.asarray(pr_results.box.ap, dtype=float)
    overall_map50 = float(pr_results.box.map50)
    overall_map50_95 = float(pr_results.box.map)

    if conf_thres is None:
        f1_curve = np.asarray(pr_results.box.f1_curve, dtype=float)  # (nc, 1000)
        px = np.asarray(pr_results.box.px, dtype=float)              # (1000,)
        if f1_curve.size > 0 and px.size > 0:
            best_idx = int(np.argmax(f1_curve.mean(axis=0)))
            eval_conf = float(np.clip(px[best_idx], 0.01, 0.95))
        else:
            eval_conf = 0.25
        conf_mode = "auto (Max Macro-F1)"
    else:
        eval_conf = float(conf_thres)
        conf_mode = "manual"

    # [Pass 2] 동일 운영 임계값(eval_conf)에서 혼동 행렬 기반 P / R / F1 / Det-Acc 산출
    cm_results = model.val(
        data=data_yaml,
        split=split,
        imgsz=imgsz,
        batch=batch,
        conf=eval_conf,
        iou=iou,
        device=device,
        project=output_dir,
        name="pass2_operating_cm",
        exist_ok=True,
        plots=True,
        verbose=False,
    )

    # cm shape: (nc + 1, nc + 1), row=Predicted, col=Ground Truth, index nc=Background
    cm = np.asarray(cm_results.confusion_matrix.matrix, dtype=float)
    tp_cls = np.array([cm[i, i] for i in range(nc)], dtype=float)
    fp_cls = np.array([cm[i, :].sum() - cm[i, i] for i in range(nc)], dtype=float)
    fn_cls = np.array([cm[:, i].sum() - cm[i, i] for i in range(nc)], dtype=float)

    p_cls = tp_cls / np.maximum(tp_cls + fp_cls, 1e-12)
    r_cls = tp_cls / np.maximum(tp_cls + fn_cls, 1e-12)
    f1_cls = (2.0 * p_cls * r_cls) / np.maximum(p_cls + r_cls, 1e-12)
    det_acc_cls = tp_cls / np.maximum(tp_cls + fp_cls + fn_cls, 1e-12)

    total_tp = float(tp_cls.sum())
    total_fp = float(fp_cls.sum())
    total_fn = float(fn_cls.sum())

    overall_det_acc = total_tp / max(total_tp + total_fp + total_fn, 1e-12)
    micro_p = total_tp / max(total_tp + total_fp, 1e-12)
    micro_r = total_tp / max(total_tp + total_fn, 1e-12)
    micro_f1 = (2.0 * micro_p * micro_r) / max(micro_p + micro_r, 1e-12)
    macro_f1 = float(np.mean(f1_cls))

    print("\n" + "=" * 82)
    print(f"[YOLO26m 정밀 평가 결과] (split='{split}', conf={eval_conf:.4f} [{conf_mode}], iou={iou})")
    print(f"- 전체 탐지 정확도 (Detection Accuracy, TP/(TP+FP+FN)): {overall_det_acc:.4f} ({overall_det_acc*100:.2f}%)")
    print(f"- 전체 평균 F1-Score (Macro F1 / Micro F1)            : {macro_f1:.4f} / {micro_f1:.4f}")
    print(f"- 전체 mAP@0.5 (탐지 표준 정확도)                     : {overall_map50:.4f} ({overall_map50*100:.2f}%)")
    print(f"- 전체 mAP@0.5:0.95                                   : {overall_map50_95:.4f} ({overall_map50_95*100:.2f}%)")
    print(f"- 전체 카운트 합계                                    : TP={int(total_tp)}, FP={int(total_fp)}, FN={int(total_fn)}")
    print("-" * 82)
    for idx, cls_name in enumerate(class_names):
        print(
            f"[{cls_name:7s}] Det-Acc: {det_acc_cls[idx]:.4f} | "
            f"P: {p_cls[idx]:.4f} | R: {r_cls[idx]:.4f} | F1: {f1_cls[idx]:.4f} | "
            f"AP@0.5: {ap50_cls[idx]:.4f} | AP@0.5:0.95: {ap_cls[idx]:.4f} "
            f"(TP={int(tp_cls[idx])}, FP={int(fp_cls[idx])}, FN={int(fn_cls[idx])})"
        )
    print("=" * 82)

    summary = {
        "weights": os.path.abspath(weights_path),
        "data_yaml": os.path.abspath(data_yaml),
        "split": split,
        "conf_threshold": round(eval_conf, 6),
        "conf_mode": conf_mode,
        "iou_threshold": iou,
        "overall": {
            "det_accuracy": round(overall_det_acc, 6),
            "macro_f1": round(macro_f1, 6),
            "micro_f1": round(micro_f1, 6),
            "micro_precision": round(micro_p, 6),
            "micro_recall": round(micro_r, 6),
            "map50": round(overall_map50, 6),
            "map50_95": round(overall_map50_95, 6),
            "tp": int(total_tp),
            "fp": int(total_fp),
            "fn": int(total_fn),
        },
        "per_class": {
            cls_name: {
                "det_accuracy": round(float(det_acc_cls[i]), 6),
                "precision": round(float(p_cls[i]), 6),
                "recall": round(float(r_cls[i]), 6),
                "f1": round(float(f1_cls[i]), 6),
                "ap50": round(float(ap50_cls[i]), 6),
                "ap50_95": round(float(ap_cls[i]), 6),
                "tp": int(tp_cls[i]),
                "fp": int(fp_cls[i]),
                "fn": int(fn_cls[i]),
            }
            for i, cls_name in enumerate(class_names)
        },
    }

    json_path = os.path.join(output_dir, "eval_metrics.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    chart_path = os.path.join(output_dir, "final_class_metrics.png")
    plot_final_summary(
        class_names=class_names,
        precision=p_cls,
        recall=r_cls,
        f1=f1_cls,
        ap50=ap50_cls,
        det_acc=det_acc_cls,
        overall_metrics=summary["overall"],
        eval_conf=eval_conf,
        save_path=chart_path,
    )

    print(f"평가 결과 JSON 저장: {json_path}")
    print(f"평가 요약 그래프 저장: {chart_path}")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="학습된 YOLO26m 평가")
    parser.add_argument(
        "--weights",
        type=str,
        default="D:/YOLO/yolo26m/weights/best.pt",
        help="평가할 학습된 가중치 경로 (best.pt)",
    )
    parser.add_argument(
        "--data",
        type=str,
        default="D:/YOLO/yolo_data/dataset.yaml",
        help="dataset.yaml 경로",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="D:/YOLO/yolo26m/eval_results",
        help="평가 결과(JSON, 그래프, 혼동행렬) 저장 폴더",
    )
    parser.add_argument("--split", type=str, default="val", choices=["val", "test"], help="평가 데이터셋 분할")
    parser.add_argument("--imgsz", type=int, default=640, help="입력 이미지 크기")
    parser.add_argument("--batch", type=int, default=32, help="배치 크기")
    parser.add_argument("--iou", type=float, default=0.6, help="NMS IoU 임계값")
    parser.add_argument(
        "--conf",
        type=float,
        default=None,
        help="Confidence 임계값 (미지정 시 Macro F1 최대화 지점 자동 선택)",
    )
    parser.add_argument("--device", type=str, default="0", help="CUDA 디바이스 번호 또는 cpu")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate_model(
        weights_path=args.weights,
        data_yaml=args.data,
        output_dir=args.output,
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        iou=args.iou,
        conf_thres=args.conf,
        device=args.device,
    )
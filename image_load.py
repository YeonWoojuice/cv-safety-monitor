import random
import fiftyone.zoo
from fiftyone import ViewField as F
import os
import shutil

fifty_dir = "D:/dataset/fiftyone"  # 데이터 셋 로드 저장소
export_dir = "D:/dataset/yolo_data" # 최종 학습 데이터 셋 경로
merge_name = "data_merge"
split_limit = {"train": 20000, "validation": 2000} # 데이터 로드 양
SEED = 42

fiftyone.config.dataset_zoo_dir = fifty_dir
existing_datasets = fiftyone.list_datasets()
if existing_datasets:
    print(f"DB 내 기존 데이터셋 삭제: {existing_datasets}")
    for ds_name in existing_datasets:
        fiftyone.delete_dataset(ds_name)

# 사용 클래스 명 - 사람, 동물(소형 개체 제외), 사물(동적 물체)
classes = {
    "Person": [
        "Person", "Man", "Woman", "Boy", "Girl",
    ],
    "Animal": [
        "Animal", "Carnivore", "Bird", "Reptile", "Dog", "Cat", "Horse", "Cattle",
        "Bull", "Pig", "Sheep", "Goat", "Camel", "Mule", "Elephant", "Giraffe",
        "Zebra","Rhinoceros", "Hippopotamus", "Bear", "Brown bear", "Polar bear",
        "Panda", "Red panda", "Lion", "Tiger", "Leopard", "Cheetah", "Jaguar (Animal)",
        "Lynx", "Fox", "Raccoon", "Skunk", "Deer", "Antelope", "Kangaroo",
        "Koala", "Monkey", "Chicken", "Duck", "Goose", "Swan", "Turkey", "Eagle",
        "Falcon", "Owl", "Raven", "Magpie", "Ostrich", "Penguin", "Crocodile", "Tortoise", "Turtle"
    ],
    "Vehicle": [
        "Vehicle", "Land vehicle", "Aircraft", "Watercraft", "Car", "Taxi",
        "Limousine", "Van", "Truck", "Bus", "Ambulance", "Motorcycle",
        "Bicycle", "Golf cart", "Cart", "Train", "Tank", "Airplane", "Helicopter",
        "Parachute", "Boat", "Barge", "Canoe", "Gondola", "Jet ski"
    ],
}

# 분류 클래스 명
class_target = ["Person", "Animal", "Vehicle"]
# 분류
c_to_p = {
    child: parent
    for parent, children in classes.items()
    for child in children
}

# 데이터 로드 (클래스 별)
temp_data = {}
for p_cls in class_target:
    tmp_name = f"_tmp_{p_cls.lower()}"
    if fiftyone.dataset_exists(tmp_name):
        fiftyone.delete_dataset(tmp_name)

    for split, limit in split_limit.items():
        split_ds = fiftyone.zoo.load_zoo_dataset(
            "open-images-v7",
            split=split,
            label_types=["detections"],
            classes=classes[p_cls],
            max_samples=limit,
            shuffle=True,
            seed=SEED,
            dataset_name=f"{tmp_name}_{split}",  # type: ignore
        )
        assert len(split_ds) > 0, f"[{p_cls} - {split}] 로드된 샘플이 0개입니다. fifty_dir 캐시를 확인하세요."
        split_ds.tag_samples(split)  # 태그 명시적 보장

        if not fiftyone.dataset_exists(tmp_name):
            split_ds.clone(tmp_name)
        else:
            fiftyone.load_dataset(tmp_name).merge_samples(split_ds)

        fiftyone.delete_dataset(f"{tmp_name}_{split}")

    temp_data[p_cls] = fiftyone.load_dataset(tmp_name)

# 단일 데이터셋으로 병합
if fiftyone.dataset_exists(merge_name):
    fiftyone.delete_dataset(merge_name)
merge_data = temp_data["Person"].clone(merge_name)
for p_cls in ["Animal", "Vehicle"]:
    merge_data.merge_samples(temp_data[p_cls])

# 개별 로드 데이터 셋 삭제
for p_cls in class_target:
    fiftyone.delete_dataset(f"_tmp_{p_cls.lower()}")

# 사용 클래스가 아닌 클래스는 제거
merge_data.filter_labels(
    "ground_truth",
    F("label").is_in(list(c_to_p.keys())),
    only_matches=False,
).save("ground_truth")

# 3개의 클래스 분류로 치환
merge_data.map_labels("ground_truth", c_to_p).save("ground_truth")

# Iou 연산, 바운딩 박스 중복 확인
def compute_iou(box_a, box_b):
    ax1, ay1, aw, ah = box_a
    bx1, by1, bw, bh = box_b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh

    inter_w = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    inter_h = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter_area = inter_w * inter_h # 교집합
    union_area = (aw * ah) + (bw * bh) - inter_area # 합집합
    return inter_area / union_area if union_area > 0 else 0.0 # IoU 결과 값

# 동일 객체 바운딩 박스 중복 제거
cleaned_detections = []
for field in merge_data.values("ground_truth"):
    if field is None or not field.detections:
        cleaned_detections.append(field)
        continue

    kept = []
    for det in field.detections:
        is_dup = any(
            existing.label == det.label # 같은 클래스
            and compute_iou(existing.bounding_box, det.bounding_box) >= 0.90 # 90% 이상 겹침
            for existing in kept
        )
        if not is_dup:
            kept.append(det)
    field.detections = kept
    cleaned_detections.append(field)

merge_data.set_values("ground_truth", cleaned_detections)

# 바운딩 박스가 없는 샘플 제거
empty_samples = merge_data.match(
    ~F("ground_truth.detections").exists()
    | (F("ground_truth.detections").length() == 0)
)
if len(empty_samples) > 0:
    merge_data.delete_samples(empty_samples)

# 클래스 분포 균형화
rng = random.Random(SEED)
labels_expr = F("ground_truth.detections.label")

for split in ["train", "validation"]:
    split_view = merge_data.match_tags(split)
    class_counts = {
        cls: len(split_view.match(labels_expr.contains(cls)))
        for cls in class_target
    }
    target_count = min(class_counts.values()) # 가장 적은 클래스 갯수

    # 상대적으로 갯수가 많은 클래스에서 랜덤 제거
    for cls in class_target:
        excess = class_counts[cls] - target_count
        if excess <= 0:
            continue

        # 이미지에 클래스가 하나만 존재하는 경우를 우선으로 제거
        solo = labels_expr.contains(cls)
        for other in [c for c in class_target if c != cls]:
            solo = solo & ~labels_expr.contains(other)

        # 제거가 더 필요하면 랜덤 제거 (시드)
        candidate_ids = split_view.match(solo).values("id")
        drop_n = min(excess, len(candidate_ids))
        if drop_n > 0:
            merge_data.delete_samples(rng.sample(candidate_ids, drop_n))

# 클래스 분류 ID (0: Person, 1: Animal, 2: Vehicle)
merge_data.classes["ground_truth"] = class_target
merge_data.persistent = True
merge_data.save()

if os.path.exists(export_dir):
    shutil.rmtree(export_dir)

# 처리 데이터 셋 확인
for split in ["train", "validation"]:
    sv = merge_data.match_tags(split)
    assert len(sv) > 0, f"[{split.upper()}] 내보낼 샘플이 0개입니다."
    img_dist = {c: len(sv.match(labels_expr.contains(c))) for c in class_target}
    box_dist = sv.count_values("ground_truth.detections.label")
    print(f"[{split.upper()}] 고유 이미지 수: {len(sv)} | 클래스별 포함 이미지: {img_dist} | 박스 수: {box_dist}")

# YOLO 학습용 포멧 및 dataset.yaml
for fo_split, yolo_split in [("train", "train"), ("validation", "val")]:
    view = merge_data.match_tags(fo_split)
    view.export(
        export_dir=export_dir,
        dataset_type=fiftyone.types.YOLOv5Dataset,
        label_field="ground_truth",
        split=yolo_split,
        classes=class_target,
        export_media=True,
    )
    img_cnt = len(os.listdir(os.path.join(export_dir, "images", yolo_split)))
    lbl_cnt = len(os.listdir(os.path.join(export_dir, "labels", yolo_split)))
    print(f"[EXPORT - {yolo_split}] 이미지: {img_cnt}개, 라벨: {lbl_cnt}개")

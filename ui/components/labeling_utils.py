import os
import json
from datetime import datetime
from ml.dataset import convert_labels_to_yolo

LABELS_BASE_DIR = "labels"

# 버전별 라벨 파일 경로 생성
def get_label_file(image_name, version):
    version_dir = os.path.join(LABELS_BASE_DIR, version)
    os.makedirs(version_dir, exist_ok=True)
    return os.path.join(version_dir, f"{image_name}.json")

# 라벨 저장
def save_labels(image_name, labels, version):
    file_path = get_label_file(image_name, version)
    with open(file_path, "w") as f:
        json.dump(labels, f, indent=2)

# 라벨 불러오기
def load_labels(image_name, version):
    file_path = get_label_file(image_name, version)
    if os.path.exists(file_path):
        with open(file_path, "r") as f:
            return json.load(f)
    return []

# 버전 목록 가져오기
def get_versions():
    if not os.path.exists(LABELS_BASE_DIR):
        return []
    return [d for d in os.listdir(LABELS_BASE_DIR) if os.path.isdir(os.path.join(LABELS_BASE_DIR, d))]


# 새 버전 생성 (타임스탬프 기반)
def create_new_version():
    new_version = datetime.now().strftime("v%Y%m%d_%H%M%S")
    os.makedirs(os.path.join(LABELS_BASE_DIR, new_version), exist_ok=True)
    return new_version

# 클래스별 라벨 분포 집계
def get_label_distribution(version):
    version_dir = os.path.join(LABELS_BASE_DIR, version)
    if not os.path.exists(version_dir):
        return {}
    dist = {}
    for fname in os.listdir(version_dir):
        if fname.endswith('.json'):
            with open(os.path.join(version_dir, fname), 'r') as f:
                labels = json.load(f)
                for label in labels:
                    cls = label.get('class', 'unknown')
                    dist[cls] = dist.get(cls, 0) + 1
    return dist

# 전체 라벨링 박스 수 집계 (버전별/전체)
def get_total_label_count(version=None):
    base_dir = LABELS_BASE_DIR
    versions = [version] if version else get_versions()
    total = 0
    for v in versions:
        dist = get_label_distribution(v)
        total += sum(dist.values())
    return total

# 라벨 저장 시 COCO(JSON)와 YOLO(txt) 동시 저장
# 기존 save_labels 함수 확장

def save_labels_dual(image_name, labels, version, images_dir, class_map):
    # COCO 스타일 저장
    file_path = get_label_file(image_name, version)
    with open(file_path, "w") as f:
        json.dump(labels, f, indent=2)
    # YOLO 포맷 저장
    output_dir = os.path.join("labels_yolo", version)
    os.makedirs(output_dir, exist_ok=True)
    # 단일 이미지만 변환
    img_path = os.path.join(images_dir, image_name)
    if os.path.exists(img_path):
        from PIL import Image
        img = Image.open(img_path)
        w, h = img.width, img.height
        yolo_lines = []
        for label in labels:
            cls = label['class']
            class_id = class_map.get(cls, -1)
            if class_id == -1:
                continue
            x1, y1, x2, y2 = label['bbox']
            x_center = ((x1 + x2) / 2) / w
            y_center = ((y1 + y2) / 2) / h
            box_w = (x2 - x1) / w
            box_h = (y2 - y1) / h
            yolo_lines.append(f"{class_id} {x_center:.6f} {y_center:.6f} {box_w:.6f} {box_h:.6f}")
        with open(os.path.join(output_dir, image_name + '.txt'), 'w') as f:
            f.write('\n'.join(yolo_lines))

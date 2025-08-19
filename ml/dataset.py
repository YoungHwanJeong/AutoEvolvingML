from torch.utils.data import Dataset
import random
import os
import json
from PIL import Image

class MixedDataset(Dataset):
    def __init__(self, user_data, public_data, user_ratio=0.5):
        self.user_data = user_data
        self.public_data = public_data
        self.user_ratio = user_ratio
        self.length = len(user_data) + len(public_data)
        self.indices = self._make_indices()
    def _make_indices(self):
        user_count = int(self.length * self.user_ratio)
        public_count = self.length - user_count
        user_indices = [("user", i % len(self.user_data)) for i in range(user_count)]
        public_indices = [("public", i % len(self.public_data)) for i in range(public_count)]
        indices = user_indices + public_indices
        random.shuffle(indices)
        return indices
    def __getitem__(self, idx):
        src, i = self.indices[idx]
        if src == "user":
            return self.user_data[i]
        else:
            return self.public_data[i]
    def __len__(self):
        return self.length

# YOLO 포맷 변환 함수
# labels_dir: 라벨링 데이터 폴더 (labels/<version>/)
# images_dir: 이미지 폴더
# output_dir: YOLO 포맷 라벨 저장 폴더
# class_map: {class_name: class_id}
def convert_labels_to_yolo(labels_dir, images_dir, output_dir, class_map):
    os.makedirs(output_dir, exist_ok=True)
    for label_file in os.listdir(labels_dir):
        if not label_file.endswith('.json'):
            continue
        image_name = label_file.replace('.json', '')
        image_path = os.path.join(images_dir, image_name)
        if not os.path.exists(image_path):
            continue
        with open(os.path.join(labels_dir, label_file), 'r') as f:
            labels = json.load(f)
        img = Image.open(image_path)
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

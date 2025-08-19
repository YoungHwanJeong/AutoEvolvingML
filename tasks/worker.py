from celery import Celery
from ml.dataset import MixedDataset, convert_labels_to_yolo
from ml.hf_utils import load_hf_model, train_hf_model
import os

celery_app = Celery('tasks', broker='redis://localhost:6379/0')

@celery_app.task
def train_model(version, public_dataset, user_ratio, params):
    hf_model_name = params.get("hf_model")
    yolo_labels_dir = params.get("yolo_labels_dir")
    class_map = params.get("class_map")
    images_dir = "data/images"
    user_data = []
    for label_file in os.listdir(yolo_labels_dir):
        if not label_file.endswith('.txt'):
            continue
        image_name = label_file.replace('.txt', '')
        image_path = os.path.join(images_dir, image_name)
        if not os.path.exists(image_path):
            continue
        # TODO: YOLO txt 파싱 및 샘플 생성
        # user_data.append(...)
    public_data = []  # TODO: 공개 데이터셋 로드 및 YOLO 포맷 변환
    dataset = MixedDataset(user_data, public_data, user_ratio)
    if hf_model_name:
        model = load_hf_model(hf_model_name)
        output_dir = f"models/{version}_{hf_model_name.replace('/', '_')}"
        train_hf_model(model, dataset, None, output_dir, epochs=5, batch_size=8)
        print(f"[허깅페이스 YOLO 학습] version={version}, model={hf_model_name}, output_dir={output_dir}")
    else:
        print(f"[YOLO 학습] version={version}, public_dataset={public_dataset}, user_ratio={user_ratio}, yolo_labels_dir={yolo_labels_dir}")
    return True

@celery_app.task
def evaluate_model(model_id):
    # ...평가 로직...
    pass

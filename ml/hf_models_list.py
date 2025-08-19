from huggingface_hub import list_models

def get_yolo_models():
    # 허깅페이스에서 YOLO 관련 모델만 필터링
    models = list_models(filter="yolo")
    return [m.modelId for m in models]

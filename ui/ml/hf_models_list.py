from huggingface_hub import list_models

def get_yolo_models():
    models = list_models(filter="yolo")
    return [m.modelId for m in models]

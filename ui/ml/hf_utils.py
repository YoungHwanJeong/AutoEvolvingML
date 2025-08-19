from transformers import AutoModelForObjectDetection, AutoTokenizer, TrainingArguments, Trainer
import torch

def load_hf_model(model_name, num_classes=None):
    model = AutoModelForObjectDetection.from_pretrained(model_name)
    if num_classes is not None:
        # 일부 모델은 head를 재설정해야 함
        # 예시: model.head = CustomHead(num_classes)
        pass
    return model

def train_hf_model(model, train_dataset, eval_dataset, output_dir, epochs=5, batch_size=8):
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        logging_dir=f"{output_dir}/logs",
        logging_steps=10,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
    )
    trainer.train()
    trainer.save_model(output_dir)
    return output_dir

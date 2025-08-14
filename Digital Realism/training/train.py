from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer
from transformers import BitsAndBytesConfig
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
import os
import torch

# ===== НАСТРОЙКИ =====
LOCAL_MODEL_PATH = "Здесь вставляйте путь к модели"
HF_MODEL_ID = "Qwen/Qwen1.5-0.5B-Chat" #модель
DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "dataset.jsonl")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "models", "digital_realism-lora")

# ===== ИСТОЧНИК МОДЕЛИ =====
model_src = LOCAL_MODEL_PATH if os.path.isdir(LOCAL_MODEL_PATH) else HF_MODEL_ID

# ===== ТОКЕНИЗАТОР =====
tokenizer = AutoTokenizer.from_pretrained(model_src, use_fast=False, trust_remote_code=True)
if tokenizer.pad_token is None and tokenizer.eos_token is not None:
    tokenizer.pad_token = tokenizer.eos_token

# ===== КОНФИГ QUANTIZATION =====
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
)

# ===== МОДЕЛЬ =====
model = AutoModelForCausalLM.from_pretrained(
    model_src,
    quantization_config=bnb_config,
    torch_dtype=torch.float16,
    device_map="auto",
    trust_remote_code=True,
)

model = prepare_model_for_kbit_training(model)

# ===== LoRA КОНФИГ =====
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["W_pack", "o_proj", "down_proj", "up_proj", "gate_proj"],
    lora_dropout=0.05,
    task_type="CAUSAL_LM",
)
model = get_peft_model(model, lora_config)

# ===== ДАТАСЕТ =====
dataset = load_dataset("json", data_files=DATA_PATH)

def format(example):
    text = example["text"]
    prompt = f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"
    enc = tokenizer(
        prompt,
        truncation=True,
        max_length=1024,
        padding="max_length"  # гарантируем одинаковую длину
    )
    enc["labels"] = enc["input_ids"].copy()
    return enc

dataset = dataset.map(format, remove_columns=dataset["train"].column_names)

# ===== ОБУЧЕНИЕ =====
args = TrainingArguments(
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
    warmup_steps=0,
    max_steps=10, #изменяймое значение, советую не больше 1к, для теста поставил 10, ставьте 200-300 для начала обучения
    learning_rate=1e-4,
    fp16=True,
    logging_steps=1,
    output_dir=OUTPUT_DIR,
    save_total_limit=1,

    
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=dataset["train"],
)

checkpoint_dir = "Здесь вставляйте свой путь четпоинта"
checkpoints = [d for d in os.listdir(checkpoint_dir) if d.startswith("checkpoint-")]
if checkpoints:
    last_checkpoint = os.path.join(checkpoint_dir, sorted(checkpoints, key=lambda x: int(x.split('-')[-1]))[-1])
    print(f"[INFO] Обучение продолжается с {last_checkpoint}")
    trainer.train(resume_from_checkpoint=last_checkpoint)
else:
    print("[INFO] Обучение начато с нуля")
    trainer.train()

# ===== СОХРАНЕНИЕ =====
model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

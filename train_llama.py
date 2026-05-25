import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTConfig, SFTTrainer

# 1. Llama-3-8B (Meta)
model_name = "meta-llama/Meta-Llama-3-8B-Instruct"

# 2. Kvantešana (4-bit)
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

# 3. Tokenizators un modelis
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right" # Важно для обучения

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True
)

# 4. LoRA konfigurācija
peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj", "k_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)

model = prepare_model_for_kbit_training(model)
model = get_peft_model(model, peft_config)

# 5. Datu ielāde
dataset = load_dataset("json", data_files="train.jsonl", split="train")

# Promptu formatēšanas funkcija (Llama-3 stils)
def formatting_prompts_func(example):
    # Возвращаем СТРОКУ для одного примера
    text = (
        f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{example['instruction']}<|eot_id|>"
        f"<|start_header_id|>user<|end_header_id|>\n\n{example['input']}<|eot_id|>"
        f"<|start_header_id|>assistant<|end_header_id|>\n\n{example['output']}<|eot_id|>"
    )
    return text

# 6. Mācīšanas iestatījumi
sft_config = SFTConfig(
    output_dir="./results",
    dataset_text_field="text",
    max_seq_length=256, 
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
    optim="paged_adamw_32bit", 
    save_steps=50,
    logging_steps=1,
    learning_rate=2e-4,
    fp16=False,   
    bf16=False,  
    max_steps=400,
    warmup_steps=20,        
    lr_scheduler_type="cosine",
    report_to="none",
    # Добавляем принудительное отключение использования bfloat16 в весах
    torch_compile=False,
)

# 7. Mācīšanas process
trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    args=sft_config,
    formatting_func=formatting_prompts_func,
)

print("Sāku apmācīt modeli Llama-3...")
trainer.train()

# 8. Rezultātu saglabāšana
trainer.model.save_pretrained("llama3_latvian_gec_adapter")
print("Mācības ir pabeigtas. Adapteris ir saglabāts!")
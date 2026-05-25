import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

model_id = "meta-llama/Meta-Llama-3-8B-Instruct"
adapter_path = "./llama3_latvian_gec_adapter"

# 1. Настройка квантования (чтобы влезло в 8ГБ VRAM)
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

# 2. Загрузка токенизатора и модели в 4 битах
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True
)

# 3. Подключаем твой адаптер
model = PeftModel.from_pretrained(model, adapter_path)
model.eval()

def fix_text(instruction, input_text):
    # Тот же формат, что при обучении
    prompt = (
        f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{instruction}<|eot_id|>"
        f"<|start_header_id|>user<|end_header_id|>\n\n{input_text}<|eot_id|>"
        f"<|start_header_id|>assistant<|end_header_id|>\n\n"
    )
    
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs, 
            max_new_tokens=128,
            do_sample=True,
            temperature=0.1,
            top_p=0.9,
            eos_token_id=tokenizer.eos_token_id
        )
    
    # Декодируем и очищаем от промпта
    full_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    # Берем только то, что идет после слова "assistant"
    response = full_text.split("assistant")[-1].strip()
    return response

# --- ТЕСТЫ ---
instruction = "Izlabo gramatikas un ortogrāfijas kļūdas sniegtajā latviešu valodas tekstā, saglabājot teikuma jēgu."
test_sentences = [
    "Es iet uz skola vakar.",
    "Viņam nepatīk šis grāmata.",
    "Mēs gribam braukt uz Rīga rīt."
]

print("\n--- Modelis sāk labot tekstus ---\n")
for text in test_sentences:
    corrected = fix_text(instruction, text)
    print(f"Original: {text}")
    print(f"Fixed:    {corrected}")
    print("-" * 30)
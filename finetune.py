import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainingArguments
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer
from datasets import load_dataset

# 1. Configuração de Quantização 4-bits [cite: 14]
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
)

model_id = "nousresearch/llama-2-7b-hf" # Exemplo de Llama 2 [cite: 4]
model = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=bnb_config)

# 2. Configuração do LoRA [cite: 17, 18, 19, 20, 21]
lora_config = LoraConfig(
    r=64,
    lora_alpha=16,
    lora_dropout=0.1,
    task_type="CAUSAL_LM"
)
model = get_peft_model(model, lora_config)

# 3. Argumentos de Treinamento e Otimização [cite: 31, 32, 33, 34]
training_args = TrainingArguments(
    output_dir="./results",
    per_device_train_batch_size=4,
    optim="paged_adamw_32bit", # Otimizador paginado
    learning_rate=2e-4,
    lr_scheduler_type="cosine", # Escalonador Cosseno
    warmup_ratio=0.03,          # 3% de Warmup
    save_strategy="epoch",
    logging_steps=10
)

# 4. Inicialização do SFTTrainer [cite: 23]
dataset = load_dataset("json", data_files="dataset_sintetico.jsonl", split="train")
trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    peft_config=lora_config,
    args=training_args,
    dataset_text_field="instruction" # Ajuste conforme seu JSONL
)

trainer.train()
trainer.model.save_pretrained("./modelo_final_lora") # Salvar adaptador [cite: 35]

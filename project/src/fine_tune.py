"""
Fine-tuning LLaMA-3.1-8B using Unsloth, LoRA, and 4-bit Quantization
As described in "Fine-Tuning AI Models with Limited Resources"
"""

from unsloth import FastLanguageModel
from datasets import load_dataset
from trl import SFTTrainer, SFTConfig
from unsloth import is_bfloat16_supported
import torch
import os

def format_alpaca(examples):
    alpaca_prompt = """Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
{}

### Input:
{}

### Output:
{}"""
    texts = []
    for instruction, input, output in zip(examples["instruction"], examples["input"], examples["output"]):
        text = alpaca_prompt.format(instruction, input, output) + "<|end_of_text|>"
        texts.append(text)
    return { "text" : texts, }

def main():
    max_seq_length = 2048
    dataset_path = "data/dataset_16.json"

    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"{dataset_path} not found. Run src/data_prep.py first.")

    print("Loading Base Model in 4-bit (Quantization)...")

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = "unsloth/Meta-Llama-3.1-8B-bnb-4bit",
        max_seq_length = max_seq_length,
        dtype = None,           
        load_in_4bit = True,    
    )

    print("Applying LoRA (Low-Rank Adaptation)...")
    # Applying LoRA parameters
    model = FastLanguageModel.get_peft_model(
        model,
        r = 16,  
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                          "gate_proj", "up_proj", "down_proj",],
        lora_alpha = 16,
        lora_dropout = 0,       
        bias = "none",
        use_gradient_checkpointing = "unsloth", 
        random_state = 3407,
        use_rslora = False,
        loftq_config = None,
    )

    print("Loading and Formatting Dataset...")
    dataset = load_dataset("json", data_files=dataset_path, split="train")
    dataset = dataset.map(format_alpaca, batched=True)

    print("Configuring Optimizer and Training Arguments...")
    trainer = SFTTrainer(
        model = model,
        processing_class = tokenizer,
        train_dataset = dataset,
        args = SFTConfig(
            dataset_text_field = "text",
            max_seq_length = max_seq_length,
            dataset_num_proc = 2,
            packing = False, 
            per_device_train_batch_size = 2,
            gradient_accumulation_steps = 4, 
            warmup_steps = 5,
            max_steps = 30, 
            learning_rate = 2e-4,
            fp16 = not is_bfloat16_supported(),
            bf16 = is_bfloat16_supported(),
            logging_steps = 1,
            optim = "adamw_8bit", 
            weight_decay = 0.01,
            lr_scheduler_type = "linear",
            seed = 3407,
            output_dir = "outputs",
        ),
    )

    print("Starting Model Training for 30 steps...")
    trainer_stats = trainer.train()

    print("Training complete! Saving LoRA weights...")
    model.save_pretrained("models/lora_model")
    tokenizer.save_pretrained("models/lora_model")
    print("Standard LoRA weights saved to models/lora_model.")

    # Paper's "Model File (unsloth. F16.gguf)" section
    print("Attempting to export model to f16.gguf format...")
    try:
        # Requires llama.cpp to be installed/available depending on Colab setup
        model.save_pretrained_gguf("models/lora_model", tokenizer, quantization_method = "f16")
        print("Success! F16.gguf saved inside models/lora_model.")
    except Exception as e:
        print("GGUF export skipped or failed. This is okay, standard LoRA weights are still saved.")
        print(f"Details: {e}")

if __name__ == "__main__":
    main()

# Typhoon 2 Fine-tuning

This project contains scripts to fine-tune the Typhoon 2 (Llama 3.2 based) model for Thai chat using LoRA and MLX.

## Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
   *Note: Requires `mlx` and `mlx-lm`.*

2. Prepare Data:
   Place your chat history file as `chat_history.txt` (You can export from your LINE application PC/MAC) or provide `train_data.jsonl` in the `data/` directory.
   
   Run the parser:
   ```bash
   python parse_advanced.py
   python clean_data.py
   ```

## Usage

### Chat
To chat with the fine-tuned model:

```bash
python chat.py
```

### Training
To fine-tune the model:

```bash
mlx_lm.lora --config lora_config_v7.yaml
```

## Structure

*   `chat.py`: Inference script to chat with the model.
*   `clean_data.py`: Data cleaning and preprocessing.
*   `parse_advanced.py`: Parsing chat history into MLX compatible format.
*   `lora_config_v7.yaml`: LoRA configuration file.

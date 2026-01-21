import re
import json
from datetime import datetime, timedelta

# ================= CONFIGURATION =================
INPUT_FILE = "chat_history.txt"
OUTPUT_FILE = "train_data.jsonl"
USER_NAME = "User"
TARGET_NAME = "Assistant"

MERGE_WINDOW = 10
SPLIT_WINDOW = 60

def parse_line_chat_advanced(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    conversations = []
    current_convo = []
    
    current_date = "2000.01.01"
    last_datetime = None
    last_speaker = None
    
    date_pattern = re.compile(r"^(\d{4}\.\d{2}\.\d{2})")
    msg_pattern = re.compile(r"^(\d{2}:\d{2})\s+([^\s]+)\s+(.*)$")
    
    ignore_patterns = [
        r"^รูป$", r"^Sticker$", r"^\[Sticker\]$", 
        r"^วิดีโอ$", r"^[A-Za-z0-9]+\.pdf$", # File attachments
        r"^\d{1,2}:\d{2}(:\d{2})?$", # Call logs
        r"^ยกเลิกข้อความแล้ว$"
    ]

    for line in lines:
        line = line.strip()
        if not line: continue

        date_match = date_pattern.match(line)
        if date_match:
            current_date = date_match.group(1)
            continue

        match = msg_pattern.match(line)
        if match:
            time_str, sender, content = match.groups()
            
            if any(re.match(p, content) for p in ignore_patterns):
                continue
            
            if re.match(r"^\d{1,2}:\d{2}(:\d{2})?$", content):
                continue

            full_dt_str = f"{current_date} {time_str}"
            try:
                current_dt = datetime.strptime(full_dt_str, "%Y.%m.%d %H:%M")
            except:
                continue
            
            if last_datetime and (current_dt - last_datetime).total_seconds() > (SPLIT_WINDOW * 60):
                if current_convo:
                    conversations.append(current_convo)
                    current_convo = []
                last_speaker = None 

            if sender == last_speaker and last_datetime and (current_dt - last_datetime).total_seconds() < (MERGE_WINDOW * 60):
                if current_convo:
                    current_convo[-1]['content'] += f" {content}"
            else:
                current_convo.append({"role": "user" if sender == USER_NAME else "assistant", "content": content})
                last_speaker = sender

            last_datetime = current_dt

    # Save the last conversation
    if current_convo:
        conversations.append(current_convo)

    return conversations

def convert_to_chatml(conversations):
    dataset = []
    for convo in conversations:

        if len(convo) >= 2:
            entry = {"messages": convo} 
            dataset.append(entry)
    return dataset

if __name__ == "__main__":
    print("Running Advanced Parser (Chua's Method)...")
    raw_data = parse_line_chat_advanced(INPUT_FILE)
    final_json = convert_to_chatml(raw_data)

    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        for entry in final_json:
            json.dump(entry, f, ensure_ascii=False)
            f.write('\n')

    print(f"Extracted {len(final_json)} grouped conversations.")

import json
import random
from collections import Counter
import re

# Configuration
INPUT_FILE = "train_data.jsonl"
OUTPUT_TRAIN = "data/train_cleaned.jsonl"
OUTPUT_VALID = "data/valid_cleaned.jsonl"
MAX_REPEATS = 5  
VALID_RATIO = 0.1 

def clean_text(text):
    text = re.sub(r'(.)\1{3,}', r'\1\1\1', text)
    text = text.strip()
    
    filler_pattern = r"^(อะเช|อะเค|โอเค|คค|อเค)(คับ|คะ|ค่ะ|ๆ|ฯ|ๆ|ฯ|ๆ|ช|เ|ร|ฯ|บ|ท|ต)*"
    
    match = re.match(filler_pattern, text)
    if match:
        filler_end = match.end()
        remainder = text[filler_end:].strip()
        
        if remainder:
            if random.random() < 0.95:
                text = remainder
        else:
            synonyms = [
                "โอเคคับ", "รับทราบ", "ได้เลย", "เคครับ", "ครับผม", 
                "จ้า", "อื้อ", "โอเค้", "รับทราบคับ",
                "อะเคร", "โอเคร", "จัดไป", "ได้คับ", "เคร"
            ]
            if random.random() < 0.8:
                text = random.choice(synonyms)
            else:
                text = "อะเช"
            
    return text.strip()

def is_valid_response(content):
    if "สติกเกอร์" in content:
        return False
    if not content.strip():
        return False
    return True

print(f"Reading {INPUT_FILE}...")
data = []
with open(INPUT_FILE, 'r') as f:
    for line in f:
        data.append(json.loads(line))

print(f"Total original samples: {len(data)}")

filtered_data = []
response_counts = Counter()

for item in data:
    cleaned_messages = []
    has_valid_assistant = False
    
    for m in item['messages']:
        content = clean_text(m['content'])
        
        if "สติกเกอร์" in content:
            content = content.replace("สติกเกอร์", "").strip()
            
        m['content'] = content
        
        if content:
            cleaned_messages.append(m)
            if m['role'] == 'assistant':
                has_valid_assistant = True
                response_counts[content] += 1
    
    if not has_valid_assistant:
        continue
        
    item['messages'] = cleaned_messages
    filtered_data.append(item)

print(f"Samples after removing stickers/empty: {len(filtered_data)}")

final_data = []
kept_counts = Counter()

random.seed(42)
random.shuffle(filtered_data)

for item in filtered_data:
    system_prompt = {
        "role": "system", 
        "content": "You are a helpful assistant. You speak casually."
    }
    item['messages'].insert(0, system_prompt)
    
    final_data.append(item)

print(f"Final samples after downsampling repeats: {len(final_data)}")

# Split train/valid
split_idx = int(len(final_data) * (1 - VALID_RATIO))
train_set = final_data[:split_idx]
valid_set = final_data[split_idx:]

print(f"Writing {len(train_set)} samples to {OUTPUT_TRAIN}")
with open(OUTPUT_TRAIN, 'w') as f:
    for item in train_set:
        f.write(json.dumps(item, ensure_ascii=False) + '\n')

print(f"Writing {len(valid_set)} samples to {OUTPUT_VALID}")
with open(OUTPUT_VALID, 'w') as f:
    for item in valid_set:
        f.write(json.dumps(item, ensure_ascii=False) + '\n')

# Show top retained responses
print("\nTop 10 most frequent responses now:")
for resp, count in kept_counts.most_common(10):
    print(f"  {count}x: {resp[:50]}...")

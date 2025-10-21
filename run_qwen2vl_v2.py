import os
import argparse
from ruamel.yaml import YAML
import torch
import json
import copy
import re
from PIL import Image
from tqdm import tqdm
from transformers import Qwen2VLProcessor
from modeling_qwen2_vl import Qwen2VLForConditionalGeneration

parser = argparse.ArgumentParser()
parser.add_argument('--config', default='./config/config_qwen2vl.yaml', help='global environment configs')
parser.add_argument('--model_path', default='Qwen/Qwen2-VL-7B-Instruct', help='path to Qwen2-VL model')
parser.add_argument('--data_dir', default='./data/m3cot', help='path to dataset')
parser.add_argument('--output_dir', default='./results/qwen2vl', help='output directory')
parser.add_argument('--num_selected_patches', type=int, default=64, help='number of patches to select')
parser.add_argument('--max_pixels', type=int, default=12845056, help='max pixels for Qwen2-VL')
parser.add_argument('--min_pixels', type=int, default=3136, help='min pixels for Qwen2-VL')
args = parser.parse_args()

yaml = YAML()

# Load config
if os.path.exists(args.config):
    with open(args.config, 'r') as file:
        config = yaml.load(file)
        print("Config loaded:", config)
else:
    config = {'attn': 'eager', 'MCOT': True}
    print("Using default config:", config)

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
if os.environ.get('CUDA_VISIBLE_DEVICES', -1) == -1:
    os.environ['CUDA_VISIBLE_DEVICES'] = '0'

# Dataset paths
IMG_FOLDER = os.path.join(args.data_dir, 'images/')
EVAL_FILE = os.path.join(args.data_dir, 'test.jsonl')
DATA_NAME = os.path.basename(args.data_dir)

# Create output directory
os.makedirs(os.path.join(args.output_dir, DATA_NAME), exist_ok=True)

# Load model and processor
print(f"Loading Qwen2-VL model from {args.model_path}...")
processor = Qwen2VLProcessor.from_pretrained(
    args.model_path,
    max_pixels=args.max_pixels,
    min_pixels=args.min_pixels
)

model = Qwen2VLForConditionalGeneration.from_pretrained(
    args.model_path,
    torch_dtype=torch.bfloat16,
    attn_implementation=config.get('attn', 'eager'),
    device_map='auto'
)

print(f"Model loaded successfully. Using attn_implementation={config.get('attn', 'eager')}")

# Generation config
generation_config = {
    'do_sample': True,
    'temperature': 0.7,
    'top_p': 0.9,
    'repetition_penalty': 1.2,
    'min_new_tokens': 32,
    'max_new_tokens': 512,
    'output_attentions': config.get('MCOT', True),
}

# Training example for few-shot prompting (matching original ICoT format)
TRAINING_CASE_1 = {
    'id': 'physical-commonsense-1426',
    'category': 'Status',
    'image_id': 'commonsense-physical-commonsense-49',
    'question': 'What general conclusion can you draw about this kitchen?',
    'choices': [
        'This is the kitchen of a restaurant',
        'The equipment in front has not been cleaned for a long time',
        'Someone searched in this kitchen',
        'All options are correct'
    ],
    'answer': 'D',
    'rationale': 'First, the image shows large ovens in a kitchen area that indicates it is a kitchen of a restaurant.\nTherefore, option A is correct.\nSecond, there are grease stains on the front of appliances which are indicative of not being cleaned in a while.\nSo option B is correct answer.\nThird, cabinet doors are opened up throughout the kitchen which shows someone was searching for something.\nSo option C is incorrect.\nTherefore, we can infer that option A, B and C are all correct.\nSo, option "(D) All options are correct" is correct answer.',
}

# ICoT example with coordinate-based tokens (matching original format)
ICOT_EXAMPLE_WITH_COORDS = """Question: {}
Options:
A. {}
B. {}
C. {}
D. {}

Let me analyze this step by step:

<image11-21-0-11>First, the image shows large ovens in a kitchen area that indicates it is a kitchen of a restaurant. Therefore, option A is correct.

<image4-10-23-29>Second, there are grease stains on the front of appliances which are indicative of not being cleaned in a while. So option B is correct answer.

<image21-32-1-9>Third, cabinet doors are opened up throughout the kitchen which shows someone was searching for something. So option C is incorrect.

Therefore, we can infer that option A, B and C are all correct.
Answer: {}""".format(
    TRAINING_CASE_1['question'],
    *TRAINING_CASE_1['choices'],
    TRAINING_CASE_1['answer']
)

def process_icot_tokens(text, grid_size=32):
    """
    Process ICoT coordinate tokens and convert them to patch indices.
    Matches the original ICoT processing logic.
    """
    pattern = r'<image(\d+)-(\d+)-(\d+)-(\d+)>'
    matches = re.findall(pattern, text)

    patch_requests = []
    for match in matches:
        start_h, end_h, start_w, end_w = map(int, match)
        # Ensure coordinates are within bounds
        start_h = max(0, min(start_h, grid_size - 1))
        end_h = max(0, min(end_h, grid_size))
        start_w = max(0, min(start_w, grid_size - 1))
        end_w = max(0, min(end_w, grid_size))

        # Convert 2D coordinates to patch indices
        for h in range(start_h, end_h):
            for w in range(start_w, end_w):
                if h < grid_size and w < grid_size:
                    patch_idx = h * grid_size + w
                    patch_requests.append(patch_idx)

    return patch_requests

def format_prompt_for_icot(question, choices, use_icot=False):
    """Format prompt with or without ICoT guidance."""
    prompt = f"Question: {question}\nOptions:\n"
    for i, choice in enumerate(choices):
        label = chr(65 + i)  # A, B, C, D...
        prompt += f"{label}. {choice}\n"

    if use_icot:
        # Add ICoT instruction to encourage coordinate-based reasoning
        prompt += "\nLet me analyze this step by step using specific image regions:\n"
    else:
        # Normal CoT instruction
        prompt += "\nLet me think step by step:\n"

    return prompt

def calculate_generated_text(messages, use_icot=False, return_image_masks=False):
    """
    Generate text using Qwen2-VL with optional ICoT.

    Args:
        messages: List of message dicts in Qwen2-VL format
        use_icot: Whether to enable ICoT processing
        return_image_masks: Whether to return attention-based selection
    """
    # Process inputs
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    # Set ICoT context if using coordinate-based reasoning
    if use_icot and hasattr(model, 'set_icot_context'):
        model.set_icot_context(text)

    # Extract images from messages
    image_inputs = []
    for msg in messages:
        if isinstance(msg.get('content'), list):
            for item in msg['content']:
                if isinstance(item, dict) and item.get('type') == 'image':
                    image_inputs.append(item['image'])

    inputs = processor(
        text=[text],
        images=image_inputs if image_inputs else None,
        padding=True,
        return_tensors="pt"
    )

    inputs = inputs.to(device=model.device, dtype=torch.bfloat16)

    # Generate with appropriate settings
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            **generation_config,
            enable_icot=use_icot,
            num_selected_patches=args.num_selected_patches if return_image_masks else 0,
        )

    # Decode output
    generated_ids = outputs[0][inputs['input_ids'].shape[1]:]
    generated_text = processor.decode(generated_ids, skip_special_tokens=True)

    return generated_text

def create_icot_few_shot_messages(training_case, query_data):
    """Create few-shot messages with ICoT example."""
    training_image_path = os.path.join('./data/m3cot/images', f"{training_case['id']}.png")
    query_image_path = os.path.join(IMG_FOLDER, f"{query_data['id']}.png" if DATA_NAME == 'm3cot' else query_data['image'])

    if not os.path.exists(training_image_path):
        print(f"Warning: Training image not found: {training_image_path}")
        return None

    if not os.path.exists(query_image_path):
        print(f"Warning: Query image not found: {query_image_path}")
        return None

    training_image = Image.open(training_image_path)
    query_image = Image.open(query_image_path)

    # Create few-shot conversation
    messages = [
        # Training example
        {
            "role": "user",
            "content": [
                {"type": "image", "image": training_image},
                {"type": "text", "text": ICOT_EXAMPLE_WITH_COORDS}
            ]
        },
        {
            "role": "assistant",
            "content": training_case['rationale'] + f"\nAnswer: {training_case['answer']}"
        },
        # Query example
        {
            "role": "user",
            "content": [
                {"type": "image", "image": query_image},
                {"type": "text", "text": format_prompt_for_icot(query_data['question'], query_data['choices'], use_icot=True)}
            ]
        }
    ]

    return messages

def main():
    # Load dataset
    print(f"Loading dataset from {EVAL_FILE}...")
    dataset = []
    with open(EVAL_FILE, 'r') as f:
        for line in f:
            data = json.loads(line)
            if data.get('image') is not None or DATA_NAME == 'm3cot':
                dataset.append(data)

    print(f"Loaded {len(dataset)} examples")

    # Open output files
    mcot_one_fh = open(os.path.join(args.output_dir, DATA_NAME, 'qwen2vl_mcot_one.json'), 'w')
    mcot_zero_fh = open(os.path.join(args.output_dir, DATA_NAME, 'qwen2vl_mcot_zero.json'), 'w')

    # Process each example
    for data in tqdm(dataset, desc="Processing examples"):
        image_path = os.path.join(IMG_FOLDER, f"{data['id']}.png" if DATA_NAME == 'm3cot' else data['image'])

        if not os.path.exists(image_path):
            print(f"Warning: Image not found: {image_path}")
            continue

        query_image = Image.open(image_path)

        # Zero-shot evaluation (no ICoT)
        zero_shot_messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": query_image},
                    {"type": "text", "text": format_prompt_for_icot(data['question'], data['choices'], use_icot=False)}
                ]
            }
        ]

        try:
            # Reset ICoT state for new conversation
            if hasattr(model, 'reset_icot_state'):
                model.reset_icot_state()

            zero_shot_output = calculate_generated_text(zero_shot_messages, use_icot=False, return_image_masks=False)
        except Exception as e:
            print(f"Error in zero-shot for {data['id']}: {e}")
            zero_shot_output = ""

        # One-shot evaluation with ICoT
        try:
            # Reset ICoT state for new conversation
            if hasattr(model, 'reset_icot_state'):
                model.reset_icot_state()

            one_shot_messages = create_icot_few_shot_messages(TRAINING_CASE_1, data)
            if one_shot_messages:
                one_shot_output = calculate_generated_text(one_shot_messages, use_icot=True, return_image_masks=True)
            else:
                one_shot_output = zero_shot_output
        except Exception as e:
            print(f"Error in one-shot for {data['id']}: {e}")
            one_shot_output = zero_shot_output

        # Save results
        oneshot_result = copy.deepcopy(data)
        oneshot_result['pred'] = one_shot_output
        mcot_one_fh.write(json.dumps(oneshot_result) + '\n')
        mcot_one_fh.flush()

        zeroshot_result = copy.deepcopy(data)
        zeroshot_result['pred'] = zero_shot_output
        mcot_zero_fh.write(json.dumps(zeroshot_result) + '\n')
        mcot_zero_fh.flush()

    mcot_one_fh.close()
    mcot_zero_fh.close()
    print("Evaluation complete!")

if __name__ == '__main__':
    main()
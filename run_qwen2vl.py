import os
import argparse
from ruamel.yaml import YAML
import torch
import json
import copy
from PIL import Image
from tqdm import tqdm
from transformers import Qwen2VLProcessor
from modeling_qwen2_vl import Qwen2VLForInterCoT

parser = argparse.ArgumentParser()
parser.add_argument('--config', default='./config/config_qwen2vl.yaml', help='global environment configs')
parser.add_argument('--model_path', default='Qwen/Qwen2-VL-7B-Instruct', help='path to Qwen2-VL model')
parser.add_argument('--data_dir', default='./data/m3cot', help='path to dataset')
parser.add_argument('--output_dir', default='./results/qwen2vl', help='output directory')
parser.add_argument('--num_selected_patches', type=int, default=64, help='number of patches to select')
parser.add_argument('--max_pixels', type=int, default=12845056, help='max pixels for Qwen2-VL (256*28*28*6.5)')
parser.add_argument('--min_pixels', type=int, default=3136, help='min pixels for Qwen2-VL (56*56)')
args = parser.parse_args()

yaml = YAML()

# Reading YAML config if exists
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

model = Qwen2VLForInterCoT.from_pretrained(
    args.model_path,
    torch_dtype=torch.bfloat16,
    attn_implementation=config.get('attn', 'eager'),  # REQUIRED: 'eager' for attention maps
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
    'output_attentions': config.get('MCOT', True),  # Required for ICoT
}

# Training example for few-shot prompting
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


def format_prompt(question, choices, is_few_shot=False, include_reasoning=False):
    """Format prompt for Qwen2-VL with ICoT structure."""
    prompt = f"Question: {question}\nOptions:\n"
    for i, choice in enumerate(choices):
        label = chr(65 + i)  # A, B, C, D...
        prompt += f"{label}. {choice}\n"

    if include_reasoning:
        # Add ICoT reasoning structure with visual token placeholders
        prompt += "\nLet's think step by step:\n"

    return prompt


def calculate_generated_text(messages, return_image_masks=False):
    """
    Generate text using Qwen2-VL with ICoT.

    Args:
        messages: List of message dicts in Qwen2-VL format
        return_image_masks: Whether ICoT visual token selection is enabled

    Returns:
        Generated text string
    """
    # Process inputs with Qwen2-VL processor
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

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

    # Generate with ICoT
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            **generation_config,
            num_selected_patches=args.num_selected_patches if return_image_masks else 0,
        )

    # Decode output
    generated_ids = outputs[0][inputs['input_ids'].shape[1]:]
    generated_text = processor.decode(generated_ids, skip_special_tokens=True)

    return generated_text


def main():
    # Load dataset
    print(f"Loading dataset from {EVAL_FILE}...")
    dataset = []
    with open(EVAL_FILE, 'r') as f:
        for line in f:
            data = json.loads(line)
            if data.get('image') is not None:
                dataset.append(data)

    print(f"Loaded {len(dataset)} examples")

    # Open output files
    mcot_one_fh = open(os.path.join(args.output_dir, DATA_NAME, 'qwen2vl_mcot_one.json'), 'w')
    mcot_zero_fh = open(os.path.join(args.output_dir, DATA_NAME, 'qwen2vl_mcot_zero.json'), 'w')

    # Process each example
    for data in tqdm(dataset, desc="Processing examples"):
        # Prepare image path
        if DATA_NAME == 'm3cot':
            image_path = os.path.join(IMG_FOLDER, f"{data['id']}.png")
        else:
            image_path = os.path.join(IMG_FOLDER, data['image'])

        if not os.path.exists(image_path):
            print(f"Warning: Image not found: {image_path}")
            continue

        query_image = Image.open(image_path)

        # Zero-shot evaluation
        zero_shot_prompt = format_prompt(data['question'], data['choices'], include_reasoning=True)
        zero_shot_messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": query_image},
                    {"type": "text", "text": zero_shot_prompt}
                ]
            }
        ]

        try:
            zero_shot_output = calculate_generated_text(zero_shot_messages, return_image_masks=config.get('MCOT', True))
        except Exception as e:
            print(f"Error in zero-shot for {data['id']}: {e}")
            zero_shot_output = ""

        # One-shot evaluation with ICoT example
        training_image_path = os.path.join('./data/m3cot/images', f"{TRAINING_CASE_1['id']}.png")
        if os.path.exists(training_image_path):
            training_image = Image.open(training_image_path)

            # Create few-shot prompt with ICoT reasoning
            few_shot_example = format_prompt(
                TRAINING_CASE_1['question'],
                TRAINING_CASE_1['choices'],
                include_reasoning=True
            )
            few_shot_example += f"\n{TRAINING_CASE_1['rationale']}\nAnswer: {TRAINING_CASE_1['answer']}\n\n"

            one_shot_prompt = format_prompt(data['question'], data['choices'], include_reasoning=True)

            one_shot_messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": training_image},
                        {"type": "text", "text": few_shot_example}
                    ]
                },
                {
                    "role": "assistant",
                    "content": f"{TRAINING_CASE_1['rationale']}\nAnswer: {TRAINING_CASE_1['answer']}"
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": query_image},
                        {"type": "text", "text": one_shot_prompt}
                    ]
                }
            ]

            try:
                one_shot_output = calculate_generated_text(one_shot_messages, return_image_masks=True)
            except Exception as e:
                print(f"Error in one-shot for {data['id']}: {e}")
                one_shot_output = ""
        else:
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

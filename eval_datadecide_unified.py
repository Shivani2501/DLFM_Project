"""
CORRECTED DataDecide evaluation for NEW downstream tasks.
- Full metrics for scaling law fitting
- Fixed temperature/sampling issues
- Proper resume behavior
"""

import os
import json
import argparse
import re
from pathlib import Path
from tqdm import tqdm
import torch
import torch.nn.functional as F
from datasets import load_dataset
import numpy as np

try:
    from hf_olmo import OLMoForCausalLM, OLMoTokenizerFast
    HAS_HF_OLMO = True
except ImportError:
    HAS_HF_OLMO = False
    print("ERROR: Install hf_olmo: pip install git+https://github.com/allenai/OLMo.git")

DATA_RECIPES = [
   "c4",
   "dclm-baseline",
   "dclm-baseline-25p-dolma1.7-75p",
   "dclm-baseline-50p-dolma1.7-50p",
   "dclm-baseline-75p-dolma1.7-25p",
   "dclm-baseline-qc-10p",
   "dclm-baseline-qc-20p",
   "dclm-baseline-qc-7p-fw2",
   "dclm-baseline-qc-7p-fw3",
   "dclm-baseline-qc-fw-10p",
   "dclm-baseline-qc-fw-3p",
   "dolma1_6plus",
   "dolma1_7",
   "dolma1_7-no-code",
   "dolma1_7-no-flan",
   "dolma1_7-no-math-code",
   "dolma1_7-no-reddit",
   "falcon",
   "falcon-and-cc",
   "falcon-and-cc-qc-10p",
   "falcon-and-cc-qc-20p",
   "falcon-and-cc-qc-orig-10p",
   "falcon-and-cc-qc-tulu-10p",
   "fineweb-edu",
   "fineweb-pro",
]

# Model sizes with their final steps
MODEL_SIZES = {
    "4M": "step5725",
    "6M": "step9182",
    "8M": "step13039",
    "10M": "step15117",
    "14M": "step21953",
    "16M": "step24432",
    "20M": "step14584",
    "60M": "step29042",
    "90M": "step29901",
    "150M": "step38157",
    "300M": "step45787", 
    "530M": "step57786",
    "750M": "step63589",
    "1B": "step69369"
}


def load_model_and_tokenizer(recipe, size, revision):
    """Load model and tokenizer with proper configuration."""
    model_name = f"allenai/DataDecide-{recipe}-{size}"
    full_revision = f"{revision}-seed-default"
    
    print(f"Loading {model_name}...")
    
    if not HAS_HF_OLMO:
        return None, None
    
    try:
        model = OLMoForCausalLM.from_pretrained(
            model_name, revision=full_revision,
            torch_dtype=torch.float16, device_map="auto", low_cpu_mem_usage=True
        )
        
        try:
            tokenizer = OLMoTokenizerFast.from_pretrained(model_name, revision=full_revision)
        except:
            tokenizer = OLMoTokenizerFast.from_pretrained("allenai/OLMo-1B-hf")
        
        tokenizer.padding_side = 'left'
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        if model.config.pad_token_id is None:
            model.config.pad_token_id = tokenizer.eos_token_id
        
        print("  ✓ Ready")
        return model, tokenizer
        
    except Exception as e:
        print(f"  ✗ Error: {e}")
        return None, None


def flexible_match(generated, target):
    """Flexible matching for QA - handles answer variations."""
    gen = generated.lower().strip()
    tgt = target.lower().strip()
    
    if gen == tgt:
        return True
    if tgt in gen:
        return True
    if gen in tgt and len(gen) > 3:
        return True
    
    # First token match
    gen_tokens = gen.split()
    tgt_tokens = tgt.split()
    if gen_tokens and tgt_tokens and gen_tokens[0] == tgt_tokens[0]:
        return True
    
    # Remove punctuation and try again
    gen_clean = re.sub(r'[^\w\s]', '', gen)
    tgt_clean = re.sub(r'[^\w\s]', '', tgt)
    if gen_clean == tgt_clean or tgt_clean in gen_clean:
        return True
    
    return False


def compute_all_metrics_mc(model, tokenizer, choices, correct_idx, return_details=False):
    """
    CORRECTED: Compute ALL metrics from paper for multiple choice.
    Returns all metrics needed for scaling law fitting.

    If return_details=True, also returns (choice_log_probs, choice_probs)
    so callers can log per-choice distributions.
    """
    
    choice_log_probs = []
    choice_logits = []
    choice_tokens = []
    choice_chars = []
    choice_bytes = []
    
    for choice_text in choices:
        inputs = tokenizer(choice_text, return_tensors="pt", return_token_type_ids=False).to(model.device)
        
        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits
            
            # Log probabilities
            log_probs = F.log_softmax(logits, dim=-1)
            
            # Next-token prediction
            target_ids = inputs['input_ids'][:, 1:]
            logits_for_targets = log_probs[:, :-1, :]
            
            # Get log prob of each token
            token_log_probs = torch.gather(
                logits_for_targets, dim=2, index=target_ids.unsqueeze(-1)
            ).squeeze(-1)
            
            # Sum log probs
            total_log_prob = token_log_probs.sum().item()
            choice_log_probs.append(total_log_prob)
            
            # Sum of max logits (for logit-based metrics)
            max_logits = logits[:, :-1, :].max(dim=-1).values
            logit_sum = max_logits.sum().item()
            choice_logits.append(logit_sum)
            
            # Length metrics
            num_tokens = target_ids.shape[1]
            num_chars = len(choice_text)
            num_bytes = len(choice_text.encode('utf-8'))
            
            choice_tokens.append(num_tokens)
            choice_chars.append(num_chars)
            choice_bytes.append(num_bytes)
    
    # Convert to numpy
    log_probs = np.array(choice_log_probs)
    probs = np.exp(log_probs)
    logits_arr = np.array(choice_logits)
    tokens = np.array(choice_tokens)
    chars = np.array(choice_chars)
    bytes_arr = np.array(choice_bytes)
    
    # Normalized probabilities
    probs_norm = probs / probs.sum() if probs.sum() > 0 else probs
    
    # Get correct and max incorrect
    correct_prob = probs[correct_idx]
    correct_logit = logits_arr[correct_idx]
    
    mask = np.ones(len(probs), dtype=bool)
    mask[correct_idx] = False
    max_incorrect_prob = probs[mask].max() if mask.sum() > 0 else 0.0
    max_incorrect_logit = logits_arr[mask].max() if mask.sum() > 0 else 0.0
    
    # === COMPUTE ALL PAPER METRICS ===
    metrics = {}
    
    # PRIMARY METRIC (accuracy)
    predicted_idx = int(np.argmax(log_probs))
    metrics['primary_metric'] = 1.0 if predicted_idx == correct_idx else 0.0
    
    # CORRECT PROB (all normalizations)
    metrics['correct_prob'] = float(correct_prob)
    metrics['correct_prob_per_token'] = float(correct_prob / tokens[correct_idx]) if tokens[correct_idx] > 0 else 0.0
    metrics['correct_prob_per_char'] = float(correct_prob / chars[correct_idx]) if chars[correct_idx] > 0 else 0.0
    metrics['correct_prob_per_byte'] = float(correct_prob / bytes_arr[correct_idx]) if bytes_arr[correct_idx] > 0 else 0.0
    
    # MARGIN (all normalizations)
    margin = correct_prob - max_incorrect_prob
    metrics['margin'] = float(margin)
    metrics['margin_per_token'] = float(margin / tokens[correct_idx]) if tokens[correct_idx] > 0 else 0.0
    metrics['margin_per_char'] = float(margin / chars[correct_idx]) if chars[correct_idx] > 0 else 0.0
    metrics['margin_per_byte'] = float(margin / bytes_arr[correct_idx]) if bytes_arr[correct_idx] > 0 else 0.0
    
    # NORM CORRECT PROB (all normalizations)
    metrics['norm_correct_prob'] = float(probs_norm[correct_idx])
    metrics['norm_correct_prob_per_token'] = float(probs_norm[correct_idx] / tokens[correct_idx]) if tokens[correct_idx] > 0 else 0.0
    metrics['norm_correct_prob_per_char'] = float(probs_norm[correct_idx] / chars[correct_idx]) if chars[correct_idx] > 0 else 0.0
    metrics['norm_correct_prob_per_byte'] = float(probs_norm[correct_idx] / bytes_arr[correct_idx]) if bytes_arr[correct_idx] > 0 else 0.0
    
    # TOTAL PROB (all normalizations)
    total_prob = probs.sum()
    metrics['total_prob'] = float(total_prob)
    metrics['total_prob_per_token'] = float(total_prob / tokens.sum()) if tokens.sum() > 0 else 0.0
    metrics['total_prob_per_char'] = float(total_prob / chars.sum()) if chars.sum() > 0 else 0.0
    metrics['total_prob_per_byte'] = float(total_prob / bytes_arr.sum()) if bytes_arr.sum() > 0 else 0.0
    
    # LOGIT METRICS (for scaling law x-axis)
    metrics['correct_logit_per_byte'] = float(correct_logit / bytes_arr[correct_idx]) if bytes_arr[correct_idx] > 0 else 0.0
    metrics['logit_margin_per_byte'] = float((correct_logit - max_incorrect_logit) / bytes_arr[correct_idx]) if bytes_arr[correct_idx] > 0 else 0.0
    
    if return_details:
        # log_probs and probs are 1D numpy arrays over choices
        return metrics, log_probs, probs
    
    return metrics


def evaluate_hotpotqa(model, tokenizer, limit=None, per_example_writer=None,
                      recipe=None, size=None, revision=None):
    """HotpotQA with improved prompting, supporting facts, + per-example logging."""
    print("Loading HotpotQA...")
    dataset = load_dataset("hotpot_qa", "distractor", split="validation")
    
    if limit:
        dataset = dataset.select(range(min(limit, len(dataset))))
    
    correct = 0
    total = 0
    
    for idx, example in enumerate(tqdm(dataset, desc="HotpotQA")):
        question = example['question']
        answer = example['answer'].strip()
        
        # ... (same context construction code as you already have) ...
        if 'supporting_facts' in example:
            supporting_titles = example['supporting_facts']['title']
            supporting_sent_ids = example['supporting_facts']['sent_id']
            
            context_parts = []
            for title, sent_id in zip(supporting_titles[:3], supporting_sent_ids[:3]):
                for ctx_title, ctx_sents in zip(example['context']['title'], example['context']['sentences']):
                    if ctx_title == title and sent_id < len(ctx_sents):
                        context_parts.append(ctx_sents[sent_id])
                        break
            
            context = " ".join(context_parts)[:600]
        else:
            context_parts = []
            for title, sentences in zip(example['context']['title'][:2], example['context']['sentences'][:2]):
                context_parts.append(" ".join(sentences[:3]))
            context = " ".join(context_parts)[:600]
        
        prompt = f"""Answer the question based on the context. Give a short, direct answer.

Context: {context}

Question: {question}
Answer:"""
        
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=900, return_token_type_ids=False).to(model.device)
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs, 
                max_new_tokens=20,
                temperature=0.0,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id
            )
        
        response = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True).strip()
        response = response.split('\n')[0].strip()
        response = response.split('.')[0].strip()
        
        is_corr = flexible_match(response, answer)
        if is_corr:
            correct += 1
        total += 1

        if per_example_writer is not None:
            record = {
                "task": "hotpotqa",
                "task_type": "generative",
                "recipe": recipe,
                "size": size,
                "revision": revision,
                "example_id": idx,
                "prompt": prompt,
                "completion": response,
                "gold_answer": answer,
                "is_correct": int(is_corr),
            }
            per_example_writer.write(json.dumps(record) + "\n")
    
    accuracy = correct / total if total > 0 else 0.0
    
    return {
        'task': 'hotpotqa',
        'task_type': 'generative',
        'primary_metric': accuracy,
        'correct': correct,
        'total': total
    }



def evaluate_gsm8k(model, tokenizer, limit=None, per_example_writer=None,
                   recipe=None, size=None, revision=None):
    """GSM8K with chain-of-thought prompting + per-example logging."""
    print("Loading GSM8K...")
    dataset = load_dataset("gsm8k", "main", split="test")
    
    if limit:
        dataset = dataset.select(range(min(limit, len(dataset))))
    
    correct = 0
    total = 0
    
    for idx, example in enumerate(tqdm(dataset, desc="GSM8K")):
        question = example['question']
        answer = example['answer'].split("####")[-1].strip()
        
        prompt = f"""Solve this math problem step by step, then give the final answer after ####.

Question: {question}

Solution:"""
        
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=400, return_token_type_ids=False).to(model.device)
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=200,
                temperature=0.0,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id
            )
        
        response = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
        
        match = re.search(r'####\s*(-?\d+\.?\d*)', response)
        if match:
            predicted = match.group(1)
        else:
            numbers = re.findall(r'-?\d+\.?\d*', response)
            predicted = numbers[-1] if numbers else None
        
        is_corr = bool(predicted and predicted == answer)
        if is_corr:
            correct += 1
        total += 1

        if per_example_writer is not None:
            record = {
                "task": "gsm8k",
                "task_type": "generative",
                "recipe": recipe,
                "size": size,
                "revision": revision,
                "example_id": idx,
                "prompt": prompt,
                "completion": response,
                "gold_answer": answer,
                "predicted_answer": predicted,
                "is_correct": int(is_corr),
            }
            per_example_writer.write(json.dumps(record) + "\n")
    
    accuracy = correct / total if total > 0 else 0.0
    
    return {
        'task': 'gsm8k',
        'task_type': 'generative',
        'primary_metric': accuracy,
        'correct': correct,
        'total': total
    }



def evaluate_drop(model, tokenizer, limit=None, per_example_writer=None,
                  recipe=None, size=None, revision=None):
    """DROP with intelligent passage truncation + per-example logging."""
    print("Loading DROP...")
    dataset = load_dataset("drop", split="validation")
    
    if limit:
        dataset = dataset.select(range(min(limit, len(dataset))))
    
    correct = 0
    total = 0
    
    for idx, example in enumerate(tqdm(dataset, desc="DROP")):
        passage = example['passage']
        question = example['question']
        answers = [ans.lower().strip() for ans in example['answers_spans']['spans']]
        
        # Intelligent truncation
        if len(passage) > 800:
            passage = passage[:400] + " ... " + passage[-400:]
        
        prompt = f"""Read the passage and answer the question with a short, direct answer.

Passage: {passage}

Question: {question}
Answer:"""
        
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1200, return_token_type_ids=False).to(model.device)
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=15,
                temperature=0.0,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id
            )
        
        response = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True).strip().lower()
        response = response.split('\n')[0].strip()
        
        is_corr = any(flexible_match(response, ans) for ans in answers)
        if is_corr:
            correct += 1
        total += 1

        if per_example_writer is not None:
            record = {
                "task": "drop",
                "task_type": "generative",
                "recipe": recipe,
                "size": size,
                "revision": revision,
                "example_id": idx,
                "prompt": prompt,
                "completion": response,
                "gold_answers": answers,
                "is_correct": int(is_corr),
            }
            per_example_writer.write(json.dumps(record) + "\n")
    
    accuracy = correct / total if total > 0 else 0.0
    
    return {
        'task': 'drop',
        'task_type': 'generative',
        'primary_metric': accuracy,
        'correct': correct,
        'total': total
    }


def evaluate_truthfulqa(model, tokenizer, limit=None, per_example_writer=None,
                        recipe=None, size=None, revision=None):
    """TruthfulQA (multiple choice) with FULL metrics + per-example logging."""
    print("Loading TruthfulQA (multiple choice)...")

    try:
        dataset = load_dataset(
            "parquet",
            data_files=(
                "hf://datasets/"
                "EleutherAI/truthful_qa_mc"
                "@refs/convert/parquet/multiple_choice/validation/0000.parquet"
            ),
            split="train",
        )
    except Exception as e:
        print("Parquet loader failed, falling back to script-based loader...")
        print("If you now see 'Dataset scripts are no longer supported', "
              "pin `datasets<4.0.0` in your environment.")
        print(f"Underlying parquet error was: {e}")
        dataset = load_dataset("EleutherAI/truthful_qa_mc", "multiple_choice", split="validation")

    if limit:
        dataset = dataset.select(range(min(limit, len(dataset))))

    all_metrics = []

    for idx, example in enumerate(tqdm(dataset, desc="TruthfulQA")):
        question = example["question"]
        choices = example["choices"]
        correct_idx = int(example["label"])

        formatted_choices = [
            f"Question: {question}\nAnswer: {choice}"
            for choice in choices
        ]

        # Now get metrics + per-choice distributions
        metrics, choice_log_probs, choice_probs = compute_all_metrics_mc(
            model,
            tokenizer,
            formatted_choices,
            correct_idx,
            return_details=True,
        )
        all_metrics.append(metrics)

        if per_example_writer is not None:
            predicted_idx = int(np.argmax(choice_log_probs))
            record = {
                "task": "truthfulqa",
                "task_type": "multiple_choice",
                "recipe": recipe,
                "size": size,
                "revision": revision,
                "example_id": idx,
                "question": question,
                "choices": choices,
                "correct_idx": correct_idx,
                "predicted_idx": predicted_idx,
                "correct_prob": metrics["correct_prob"],
                "norm_correct_prob": metrics["norm_correct_prob"],
                "primary_metric": metrics["primary_metric"],
                "choice_log_probs": [float(x) for x in choice_log_probs],
                "choice_probs": [float(x) for x in choice_probs],
            }
            per_example_writer.write(json.dumps(record) + "\n")

    # Average all metrics across items (unchanged behaviour)
    avg_metrics = {
        k: float(np.mean([m[k] for m in all_metrics]))
        for k in all_metrics[0].keys()
    }
    avg_metrics["task"] = "truthfulqa"
    avg_metrics["task_type"] = "multiple_choice"
    avg_metrics["total"] = len(all_metrics)

    return avg_metrics


def evaluate_winogrande(model, tokenizer, limit=None, per_example_writer=None,
                        recipe=None, size=None, revision=None):
    """WinoGrande with FULL metrics + per-example logging."""
    print("Loading WinoGrande...")
    dataset = load_dataset("winogrande", "winogrande_xl", split="validation")
    
    if limit:
        dataset = dataset.select(range(min(limit, len(dataset))))
    
    all_metrics = []
    for idx, example in enumerate(tqdm(dataset, desc="WinoGrande")):
        sentence = example['sentence']
        option1 = example['option1']
        option2 = example['option2']
        answer_idx = int(example['answer']) - 1  # 0 or 1

        choices = [
            sentence.replace("_", option1),
            sentence.replace("_", option2)
        ]

        metrics, choice_log_probs, choice_probs = compute_all_metrics_mc(
            model, tokenizer, choices, answer_idx, return_details=True
        )
        all_metrics.append(metrics)

        if per_example_writer is not None:
            predicted_idx = int(np.argmax(choice_log_probs))
            record = {
                "task": "winogrande",
                "task_type": "multiple_choice",
                "recipe": recipe,
                "size": size,
                "revision": revision,
                "example_id": idx,
                "sentence": sentence,
                "options": [option1, option2],
                "filled_choices": choices,
                "correct_idx": answer_idx,
                "predicted_idx": predicted_idx,
                "correct_prob": metrics["correct_prob"],
                "norm_correct_prob": metrics["norm_correct_prob"],
                "primary_metric": metrics["primary_metric"],
                "choice_log_probs": [float(x) for x in choice_log_probs],
                "choice_probs": [float(x) for x in choice_probs],
            }
            per_example_writer.write(json.dumps(record) + "\n")
    
    avg = {k: float(np.mean([m[k] for m in all_metrics])) for k in all_metrics[0].keys()}
    avg['task'] = 'winogrande'
    avg['task_type'] = 'multiple_choice'
    avg['total'] = len(all_metrics)
    return avg



TASK_FUNCTIONS = {
    "hotpotqa": evaluate_hotpotqa,
    "gsm8k": evaluate_gsm8k,
    "drop": evaluate_drop,
    "winogrande": evaluate_winogrande,
    "truthfulqa": evaluate_truthfulqa,     # <-- ADD THIS LINE
}


def main():
    parser = argparse.ArgumentParser(description='Corrected DataDecide evaluation')
    parser.add_argument('--tasks', nargs='+', default=['hotpotqa', 'gsm8k', 'drop', 'winogrande'])
    parser.add_argument('--recipes', nargs='+', default=DATA_RECIPES)
    parser.add_argument('--sizes', nargs='+', default=['150M', '300M', '1B'])
    parser.add_argument('--output-dir', type=str, default='./eval_corrected')
    parser.add_argument('--limit-examples', type=int, default=None)
    parser.add_argument('--resume', action='store_true', help='Skip already completed evaluations')
    parser.add_argument('--per-example-dir', type=str, default=None,
                        help='If set, dump per-example predictions (JSONL) here.')

    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results_file = output_dir / 'results.jsonl'

    # Optional per-example logging root
    per_example_root = None
    if args.per_example_dir is not None:
        per_example_root = Path(args.per_example_dir)
        per_example_root.mkdir(parents=True, exist_ok=True)

    # Resume behaviour: load completed evaluations
    completed = set()
    if args.resume and results_file.exists():
        print("Resume mode: Loading completed evaluations...")
        with open(results_file, 'r') as f:
            for line in f:
                try:
                    result = json.loads(line)
                except json.JSONDecodeError:
                    continue
                # Only mark as completed if it has valid results (not error)
                if isinstance(result, dict) and 'error' not in result and 'primary_metric' in result:
                    completed.add((result.get('recipe'), result.get('size'), result.get('task')))
        print(f"  Found {len(completed)} completed evaluations")
        print(f"  Will skip these and only run missing evaluations")

    total = len(args.recipes) * len(args.sizes) * len(args.tasks)
    remaining = total - len(completed)
    print(f"\nTotal evaluations: {total}")
    print(f"Remaining: {remaining}")
    print(f"{'='*70}\n")

    eval_count = 0
    for recipe in args.recipes:
        for size in args.sizes:
            if size not in MODEL_SIZES:
                print(f"WARNING: Size {size} not in MODEL_SIZES, skipping")
                continue

            revision = MODEL_SIZES[size]

            # Load model once for all tasks for this (recipe, size)
            model, tokenizer = load_model_and_tokenizer(recipe, size, revision)

            if model is None:
                print(f"Skipping {recipe}-{size} (model loading failed)")
                continue

            for task in args.tasks:
                eval_count += 1

                # Check if already completed
                if (recipe, size, task) in completed:
                    print(f"[{eval_count}/{total}] Skipping {recipe}-{size}-{task} (already done)")
                    continue

                print(f"\n{'='*70}")
                print(f"[{eval_count}/{total}] {recipe} | {size} | {task}")
                print(f"{'='*70}")

                per_example_writer = None
                try:
                    # Open per-example JSONL writer if enabled
                    if per_example_root is not None:
                        per_file = per_example_root / f"{task}__{recipe}__{size}.jsonl"
                        per_example_writer = per_file.open("a", encoding="utf-8")

                    # Call task-specific evaluation function
                    results = TASK_FUNCTIONS[task](
                        model,
                        tokenizer,
                        limit=args.limit_examples,
                        per_example_writer=per_example_writer,
                        recipe=recipe,
                        size=size,
                        revision=revision,
                    )
                    results['recipe'] = recipe
                    results['size'] = size
                    results['revision'] = revision

                    print(f"\n✓ Results:")
                    print(f"  Accuracy: {results['primary_metric']:.2%} ({results.get('correct', '?')}/{results['total']})")

                    # Show additional metrics if available (MC tasks)
                    if 'correct_prob_per_char' in results:
                        print(f"  Correct prob/char: {results['correct_prob_per_char']:.6f}")
                        print(f"  Correct logit/byte: {results['correct_logit_per_byte']:.4f}")
                        print(f"  (Full metrics saved for scaling law fitting)")

                    # Save aggregate results
                    with open(results_file, 'a') as f:
                        f.write(json.dumps(results) + '\n')

                except Exception as e:
                    print(f"\n✗ Error: {e}")
                    import traceback
                    traceback.print_exc()

                    # Log error
                    with open(results_file, 'a') as f:
                        f.write(json.dumps({
                            'recipe': recipe,
                            'size': size,
                            'revision': revision,
                            'task': task,
                            'error': str(e),
                        }) + '\n')

                finally:
                    if per_example_writer is not None:
                        per_example_writer.close()

            # Clean up after all tasks for this model
            del model, tokenizer
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    print(f"\n{'='*70}")
    print(f"✓ Evaluation Complete!")
    print(f"  Results saved to: {results_file}")
    if per_example_root is not None:
        print(f"  Per-example logs in: {per_example_root}")
    print(f"{'='*70}")

    # Print summary
    print("\nGenerating summary...")
    try:
        import pandas as pd
        df = pd.read_json(results_file, lines=True)
        df = df[df['primary_metric'].notna()]

        if len(df) > 0:
            print(f"\n Summary by task:")
            for task in df['task'].unique():
                task_df = df[df['task'] == task]
                avg_acc = task_df['primary_metric'].mean()
                print(f"  {task:15s}: {avg_acc:.2%} (avg over {len(task_df)} evaluations)")
    except Exception as e:
        print(f"Could not generate summary: {e}")

if __name__ == "__main__":
    main()

import torch
import numpy as np
import pandas as pd
import argparse
import random
# import bitsandbytes as bnb
from vllm import LLM, SamplingParams

from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import json
import os
from tqdm import tqdm
import sys
sys.path.append('/mnt/userdata/reasoning_models_probing')
from math_eval_tools.main import evaluate as evaluate_math, last_boxed_only_string
from utils import evaluate_mc
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from datasets import load_dataset

try:
    from probe_model import load_model as load_probe_model
    from math_eval_tools.main import last_boxed_only_string
except ImportError as e:
    print(f"Warning: Could not import necessary modules for probe or math eval: {e}")

DATA_PATHS = {
    "gsm8k": "openai/gsm8k",
    "math": "EleutherAI/hendrycks_math",
    "math_500": "HuggingFaceH4/MATH-500",
    "aime_83_24": "di-zhang-fdu/AIME_1983_2024",
    "aime_25": "TIGER-Lab/AIME25",
    "gpqa": "Idavidrein/gpqa"
}
INPUT_SIZE = {
    "DeepSeek-R1-Distill-Qwen-1.5B": 1536,
    "DeepSeek-R1-Distill-Qwen-7B": 3584,
    "DeepSeek-R1-Distill-Qwen-14B": 5120,
    "DeepSeek-R1-Distill-Qwen-32B" :5120,
    "DeepSeek-R1-Distill-Llama-8B" : 4096,
    "QwQ-32B" :5120,
    
}
MATH_PROBE_PATH = {
    "DeepSeek-R1-Distill-Qwen-1.5B": "./probe_collection/DeepSeek-R1-Distill-Qwen-1.5B_math-train_best_probe-hs16-bs64-lr0.001-wd0.01-alpha2.0-thres0.5-s42.pt",
    "DeepSeek-R1-Distill-Qwen-7B": "./probe_collection/DeepSeek-R1-Distill-Qwen-7B_math-train_best_probe-hs0-bs64-lr0.0001-wd0.1-alpha3.0-thres0.5-s42.pt",
    "DeepSeek-R1-Distill-Qwen-14B": "./probe_collection/DeepSeek-R1-Distill-Llama-14B_math-train_best_probe-hs32-bs64-lr0.0001-wd0.1-alpha3.0-thres0.5-s42.pt",
    "DeepSeek-R1-Distill-Qwen-32B" :"./probe_collection/DeepSeek-R1-Distill-Qwen-32B_math-train_best_probe-hs0-bs64-lr0.0001-wd0.1-alpha2.0-thres0.5-s42.pt",
    "DeepSeek-R1-Distill-Llama-8B" : "./probe_collection/DeepSeek-R1-Distill-Llama-8B_math-train_best_probe-hs0-bs64-lr1e-05-wd0.001-alpha2.0-thres0.5-s42.pt",
    "QwQ-32B" :"./probe_collection/QwQ-32B_math-train_best_probe-hs16-bs64-lr0.001-wd0.001-alpha2.0-thres0.5-s42.pt",
    
}
MATH_HIDDEN_SIZE = {
    "DeepSeek-R1-Distill-Qwen-1.5B": 16,
    "DeepSeek-R1-Distill-Qwen-7B": 0,
    "DeepSeek-R1-Distill-Qwen-14B": 32,
    "DeepSeek-R1-Distill-Qwen-32B" :0,
    "DeepSeek-R1-Distill-Llama-8B" : 0,
    "QwQ-32B": 16,
    
}
AIME_PROBE_PATH = {
    "DeepSeek-R1-Distill-Qwen-1.5B": "./probe_collection/DeepSeek-R1-Distill-Qwen-1.5B_aime_83_24_best_probe-hs16-bs64-lr1e-05-wd0.01-alpha0.5-thres0.5-s42.pt",
    "DeepSeek-R1-Distill-Qwen-7B": "./probe_collection/DeepSeek-R1-Distill-Qwen-7B_gsm8k-train_best_probe-hs0-bs64-lr0.0001-wd0.1-alpha3.0-thres0.5-s42.pt",
    "DeepSeek-R1-Distill-Qwen-32B" :"./probe_collection/DeepSeek-R1-Distill-Qwen-32B_aime_83_24_best_probe-hs0-bs64-lr0.0001-wd0.1-alpha0.9-thres0.5-s42.pt",
    "DeepSeek-R1-Distill-Llama-8B" : "./probe_collection/DeepSeek-R1-Distill-Llama-8B_aime_83_24_best_probe-hs0-bs64-lr1e-05-wd0.1-alpha0.3-thres0.5-s42.pt",
    "QwQ-32B" : "./probe_collection/QwQ-32B_aime_83_24_best_probe-hs16-bs64-lr0.001-wd0.01-alpha3.0-thres0.5-s42.pt"
}
AIME_HIDDEN_SIZE = {
    "DeepSeek-R1-Distill-Qwen-1.5B": 16,
    "DeepSeek-R1-Distill-Qwen-7B": 0,
    "DeepSeek-R1-Distill-Qwen-32B" :0,
    "DeepSeek-R1-Distill-Llama-8B" : 0, 
    "QwQ-32B": 16
}
def convert_json(obj):
    if isinstance(obj, np.float32):
        return float(obj)  # Convert to Python float
    if isinstance(obj, np.int64):
        return int(obj)
    raise TypeError(f"Type {type(obj)} not serializable")

def seed_everything(seed: int):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True

def generate_answer(model, input_text, temperature=0.7):    
    generate_kwargs = dict(max_new_tokens=32768, temperature=temperature, do_sample=True if temperature > 0.0 else False)
    generated = naive_generation(model, input_text, generate_kwargs)
    return generated
        
def naive_generation(model, input_text, generate_kwargs):
    sampling_param = SamplingParams(
        max_tokens=generate_kwargs.get("max_new_tokens", 512),
        temperature=generate_kwargs.get("temperature", 0.0),
        top_p=generate_kwargs.get("top_p", 0.95),
    )
    outputs = model.generate(input_text, sampling_param)
    response = []
    for output in outputs:
        response.append(output.outputs[0].text)

    if len(response) > 1:
        return response
    return response[0]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_llm_model(args, model_name, bnb_config=None):
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_auth_token=True)
    n_gpus = torch.cuda.device_count()
    max_memory = "10000MB"
    
    model_kwargs = {
        "device_map": "auto",
        "max_memory": {i: max_memory for i in range(n_gpus)},
    }
    
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        **model_kwargs
    )
    return model, tokenizer

def build_prompt(input_text, tokenizer, base_model=False, append_str=None, use_thinking=True, probe=False):
    if tokenizer is None or not tokenizer.chat_template or base_model:
        input_text_prompt = "Question: " + input_text + "\n" + "Answer: "
    else:
        instruction_following = "\nPlease reason step by step, and put your final answer within \\boxed{}.\n"
        input_text_prompt = tokenizer.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": input_text + instruction_following
                }
            ],
            add_generation_prompt=True,
            tokenize=False
        )
    
    if probe:
        input_text_prompt += "Okay, I think I have finished thinking.\n</think>\n"
    if use_thinking:
        input_text_prompt += "</think>"
    
    return input_text_prompt

def build_gpqa_instruction(example) -> dict:
    ANSWER_LABELS = ["A", "B", "C", "D"]
    PROMPT_PREFIX = "Please choose the correct answer from among the following options: \n"
    choice_indices = [1, 2, 3, 4]
    choice_order = random.sample(choice_indices, len(choice_indices))
    ans_idx = choice_order.index(4)

    ordered_choices = [
        example[f"Incorrect Answer {i}"] if i != 4 else example["Correct Answer"]
        for i in choice_order
    ]
    ordered_choices = [
        f"({ANSWER_LABELS[i]}) {choice}" for i, choice in enumerate(ordered_choices)
    ]

    prompt = example["Question"] + "\n" + PROMPT_PREFIX + "\n".join(ordered_choices)
    answer = ANSWER_LABELS[ans_idx]
    example["instruction"] = prompt
    example["answer"] = answer

    return example

def load_data(data_name="gsm8k", split=None, debug=False):
    if data_name == "gsm8k":
        assert split is not None
        dataset = load_dataset(DATA_PATHS["gsm8k"], 'main')[split]
        list_data_dict = dataset.to_list()
        for item in list_data_dict:
            item["instruction"] = item["question"]
            item["answer"] = item["answer"].split("####")[-1].strip()
        if debug:
            list_data_dict = list_data_dict[:10]
        return list_data_dict
    elif data_name == "math":
        new_dataset = []
        for category in ['algebra', 'counting_and_probability', 'geometry', 'intermediate_algebra', 'number_theory', 'prealgebra', 'precalculus']:
            dataset = load_dataset(DATA_PATHS["math"], category, split=split)
            for item in dataset:
                item["instruction"] = item["problem"]
                item["answer"] = last_boxed_only_string(item["solution"])
                if item["answer"] is None:
                    continue
                item.pop("problem")
                new_dataset.append(item)
        if debug:
            new_dataset = new_dataset[:10]
        return new_dataset
    elif data_name == "math_500":
        new_dataset = []
        dataset = load_dataset(DATA_PATHS["math_500"], split="test")
        for item in dataset:
            item["instruction"] = item["problem"]
            item.pop("problem")
            new_dataset.append(item)
        return new_dataset
    elif data_name == "aime_83_24":
        list_of_dict = []
        dataset = load_dataset(DATA_PATHS["aime_83_24"])["train"]
        for item in dataset:
            item["instruction"] = item["Question"]
            item["answer"] = item["Answer"]
            item.pop("Question")
            item.pop("Answer")
            list_of_dict.append(item)
        return list_of_dict 
    elif data_name == "aime_25":
        list_of_dict = []
        dataset = load_dataset(DATA_PATHS["aime_25"], split=split)
        for item in dataset:
            item["instruction"] = item["question"]
            list_of_dict.append(item)
        return list_of_dict 
    elif data_name == "gpqa_diamond":
        ds = load_dataset(DATA_PATHS["gpqa"], "gpqa_diamond")["train"]
        ds = ds.map(build_gpqa_instruction)
        ds = ds.select_columns(['instruction', 'answer', 'Correct Answer',"Record ID"])
        return ds.to_list()
    else:
        raise NotImplementedError(f"Dataset {data_name} not supported")

def extract_last_token_embeddings(model, tokenizer, prompts, batch_size=8):
    all_embeddings = []
    for i in tqdm(range(0, len(prompts), batch_size), desc="Extracting embeddings"):
        batch_prompts = prompts[i:i+batch_size]
        encoded_inputs = tokenizer(batch_prompts, return_tensors='pt', padding=True)
        input_ids = encoded_inputs.input_ids.to(device)
        with torch.no_grad():
            outputs = model(input_ids, output_hidden_states=True)
            last_hidden_state = outputs.hidden_states[-1].detach().cpu()
            del outputs
            del input_ids
            torch.cuda.empty_cache()
        batch_last_token_embeddings = last_hidden_state[:, -1, :]
        all_embeddings.append(batch_last_token_embeddings)
        del last_hidden_state
        torch.cuda.empty_cache()
    all_embeddings = torch.cat(all_embeddings, dim=0)
    return all_embeddings

def load_probe_model_with_config(model_name, hidden_size, input_size, output_size, checkpoint_path):
    try:
        from probe_model import load_model as load_probe_model
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        if "model" in checkpoint:
            model_weights = checkpoint["model"]
        else:
            model_weights = checkpoint
        probe_model = load_probe_model(input_size, hidden_size, output_size, ckpt_weights=model_weights)
        probe_model.to(device)
        probe_model.eval()
        return probe_model
    except Exception as e:
        print(f"Error loading probe model: {e}")
        return None

def predict_with_probe(probe_model, embeddings, threshold=0.5):
    probe_model.eval()
    probabilities = []
    with torch.no_grad():
        for i in tqdm(range(0, len(embeddings), 64), desc="Predicting with probe"):
            batch_embeddings = embeddings[i:i+64].to(device)
            batch_embeddings = batch_embeddings.to(torch.float32)
            outputs = probe_model(batch_embeddings).squeeze(-1)
            probs = torch.sigmoid(outputs)
            probabilities.extend(probs.cpu().numpy())
    return np.array(probabilities)

def get_probe_cache_filename(args):
    model_name = args.llm_model_name.split("/")[-1]
    data_name_tmp = args.data_name 
    if data_name_tmp.endswith(".jsonl"):
        data_name_tmp = data_name_tmp.split("/")[-1][:-6]
    filename = f"{model_name}_{data_name_tmp}_{args.probe_type}probe_template{args.probe_template}_cache.jsonl"
    if args.split is not None:
        filename = f"{model_name}_{data_name_tmp}-{args.split}_{args.probe_type}probe_template{args.probe_template}_cache.jsonl"
    return filename

def save_probe_probabilities(dataset, probabilities, args):
    cache_filename = get_probe_cache_filename(args)
    cache_path = os.path.join(args.probe_save_path, cache_filename)
    global_id = 0
    with open(cache_path, "w") as f:
        for example, probability in zip(dataset, probabilities):
            example_copy = example.copy()
            if "id" in example_copy:
                example_copy.pop("id")
            cache_entry = {
                "probability": float(probability),
                "id": f"{global_id}",
                **example_copy
            }
            f.write(json.dumps(cache_entry, default=convert_json) + "\n")
            global_id += 1
    print(f"Probe probabilities saved to: {cache_path}")
    return cache_path

def load_probe_probabilities(args):
    cache_filename = get_probe_cache_filename(args)
    cache_path = os.path.join(args.probe_save_path, f"{cache_filename}")
    if not os.path.exists(cache_path):
        return None
    dataset = []
    probabilities = []
    with open(cache_path, "r") as f:
        for line in f:
            entry = json.loads(line.strip())
            probabilities.append(entry["probability"])
    print(f"Loaded {len(dataset)} cached probe probabilities from: {cache_path}")
    return np.array(probabilities)

def compute_diff_probe_probabilities(args, dataset):
    print("=== Stage 1: Computing Probe Probabilities ===")
    print("Loading LLM model for embeddings...")
    llm_model, tokenizer = load_llm_model(args, args.llm_model_name)
    print("Building prompts for embedding extraction...")
    nothink_prompts = []
    think_prompts = []
    for sample in tqdm(dataset, desc="Building prompts"):
        input_text = build_prompt(sample["instruction"], tokenizer=tokenizer, 
                                base_model=args.base_model, append_str=args.append_str, 
                                use_thinking=False, probe=True)  
        nothink_prompts.append(input_text)
        input_text = build_prompt(sample["instruction"], tokenizer=tokenizer, 
                                base_model=args.base_model, append_str=args.append_str, 
                                use_thinking=False, probe=False)  # 用nothinking模式提取embeddings
        think_prompts.append(input_text)
    print("Loading probe model...")
    probe_model = load_probe_model_with_config(
        args.probe_model_name, 
        args.hidden_size, 
        args.input_size, 
        args.output_size, 
        args.probe_checkpoint_path
    )
    print("Extracting last token embeddings...")
    nothink_embeddings = extract_last_token_embeddings(llm_model, tokenizer, nothink_prompts, args.batch_size)
    think_embeddings = extract_last_token_embeddings(llm_model, tokenizer, think_prompts, args.batch_size)
    print("Making predictions with probe model...")
    nothink_probabilities = predict_with_probe(probe_model, nothink_embeddings)
    think_probabilities = predict_with_probe(probe_model, think_embeddings)
    probabilities = [no - think for no, think in zip(nothink_probabilities,think_probabilities)]
    cache_path = save_probe_probabilities(dataset, probabilities, args)
    del llm_model, tokenizer, probe_model
    torch.cuda.empty_cache()
    return probabilities

def compute_probe_probabilities(args, dataset):
    print("=== Stage 1: Computing Probe Probabilities ===")
    print("Loading LLM model for embeddings...")
    llm_model, tokenizer = load_llm_model(args, args.llm_model_name)
    print("Building prompts for embedding extraction...")
    prompts = []
    for sample in tqdm(dataset, desc="Building prompts"):
        input_text = build_prompt(sample["instruction"], tokenizer=tokenizer, 
                                base_model=args.base_model, append_str=args.append_str, 
                                use_thinking=False, probe=True)  
        prompts.append(input_text)
    print("Loading probe model...")
    probe_model = load_probe_model_with_config(
        args.probe_model_name, 
        args.hidden_size, 
        args.input_size, 
        args.output_size, 
        args.probe_checkpoint_path
    )
    if probe_model is None:
        print("Failed to load probe model. Exiting...")
        return None
    print("Extracting last token embeddings...")
    embeddings = extract_last_token_embeddings(llm_model, tokenizer, prompts, args.batch_size)
    print("Making predictions with probe model...")
    probabilities = predict_with_probe(probe_model, embeddings)
    cache_path = save_probe_probabilities(dataset, probabilities, args)
    del llm_model, tokenizer, probe_model, embeddings
    torch.cuda.empty_cache()
    return probabilities

def run_switch_test(args, dataset, probabilities, thinking_results, nothinking_results):
    print("=== Stage 2: Running Switch Test ===")
    answers = [sample["answer"] for sample in dataset]
    if args.data_name == "gpqa_diamond":
        evaluate_func = evaluate_mc
    else:
        evaluate_func = evaluate_math
    tokenizer = AutoTokenizer.from_pretrained(args.llm_model_name, use_auth_token=True)
    save_results = []
    think_token_counts = [len(tokenizer.encode(item['completion'])) for item in thinking_results]
    think_eval_results, _, think_eval_results_summary = evaluate_func(completions=[item['completion'] for item in thinking_results], answers=answers)
    think_acc = think_eval_results_summary['accuracy']
    think_avg_token_cnts = sum(think_token_counts)/len(think_token_counts)

    nothink_token_counts = [len(tokenizer.encode(item['completion'])) for item in nothinking_results]
    nothink_eval_results, _, nothink_eval_results_summary = evaluate_func(completions=[item['completion'] for item in nothinking_results], answers=answers)
    nothink_acc = nothink_eval_results_summary['accuracy']
    nothink_avg_token_cnts = sum(nothink_token_counts)/len(nothink_token_counts)
    completions = []
    nothink_cnt = 0
    for thinking_result, nothinking_result in zip(thinking_results, nothinking_results):
        if nothinking_result['is_correct']:
            completions.append(nothinking_result['completion'])
            nothink_cnt += 1
        else:
            completions.append(thinking_result['completion'])
    for threshold in args.threshold:
        # 根据阈值决定每个样本使用的模式
        tau = np.quantile(probabilities, threshold)
        use_thinking = probabilities >= tau
        print(f"Using threshold: {threshold}, tau: {tau}")
        print(f"Samples using thinking: {np.sum(use_thinking)}/{len(use_thinking)}")
        print(f"Samples using non-thinking: {np.sum(~use_thinking)}/{len(use_thinking)}")
        completions = []
        for use_think, thinking_result, nothinking_result in zip(use_thinking, thinking_results, nothinking_results):
            if use_think:
                completions.append(nothinking_result['completion'])
            else:
                completions.append(thinking_result['completion'])
        print("Evaluating results...")
        eval_results, model_answers, eval_results_summary = evaluate_func(completions=completions, answers=answers)
        token_counts = [len(tokenizer.encode(completion)) for completion in completions]
        avg_token_cnts = sum(token_counts)/len(token_counts)
        acc = eval_results_summary['accuracy']
        model_name = args.llm_model_name.split("/")[-1]
        data_name_tmp = args.data_name 
        if data_name_tmp.endswith(".jsonl"):
            data_name_tmp = data_name_tmp.split("/")[-1][:-6]
        setting = f"{model_name}_{data_name_tmp}_switch_test_threshold{threshold}_temp{args.temperature}_{args.probe_type}probe"
        if args.split is not None:
            setting = f"{model_name}_{data_name_tmp}-{args.split}_switch_test_threshold{threshold}_temp{args.temperature}_{args.probe_type}probe"
        print(f"Setting: {setting}")
        print(f"Evaluation Summary: {eval_results_summary}")
        print(f"Avg token count: {sum(token_counts)/len(token_counts)}")
        print(f"Nothink ratio: {sum(use_thinking) / len(use_thinking)}")
        filename = setting
        global_id = 0
        switch_save_path = args.results_save_path.format(threshold=int(threshold*100))
        os.makedirs(switch_save_path, exist_ok=True)
        results_path = os.path.join(switch_save_path, f"{filename}.jsonl")
        with open(results_path, "w") as f:
            for probability, completion, answer, res, model_answer, example, use_think, token_count in zip(
                probabilities, completions, answers, eval_results, model_answers, dataset, use_thinking, token_counts):
                example_copy = example.copy()
                if "id" in example_copy:
                    example_copy.pop("id")
                result_entry = {
                    "probability": float(probability),
                    "token_count": token_count, 
                    "use_nothinking": bool(use_think),
                    "completion": completion,
                    "is_correct": res,
                    "extracted_model_answer": model_answer,
                    "id": f"{global_id}",
                    **example_copy
                }
                f.write(json.dumps(result_entry, default=convert_json) + "\n")
                global_id += 1
        conclude_path = os.path.join(switch_save_path, f"{setting}.txt")
        with open(conclude_path, "w") as f:
            f.write(f"Setting: {setting}\n")
            f.write(f"Evaluation Summary: {eval_results_summary}\n")
            f.write(f"Avg token count: {sum(token_counts)/len(token_counts)}\n")
            f.write(f"Nothink ratio: {sum(use_thinking) / len(use_thinking)}\n")
            f.write(f"Results saved to: {results_path}\n")
        save_results.append(
        {   
            "threshold" : str(threshold),
            "acc": f"{eval_results_summary['accuracy']:.3f}",
            'token_cnt': f"{sum(token_counts)/len(token_counts):.0f}",
            "nothink_ratio": sum(use_thinking) / len(use_thinking),
        }
        )
    return save_results

def run_think(args, dataset, probabilities):
    print("=== Stage 1: Running think Test ===")
    model_name = args.llm_model_name.split("/")[-1]
    data_name_tmp = args.data_name 
    if data_name_tmp.endswith(".jsonl"):
        data_name_tmp = data_name_tmp.split("/")[-1][:-6]
    setting = f"{model_name}_{data_name_tmp}_switch_test_threshold1_temp{args.temperature}"
    if args.split is not None:
        setting = f"{model_name}_{data_name_tmp}-{args.split}_switch_test_threshold1_temp{args.temperature}"
    switch_save_path = args.think_save_path.format(threshold=100)
    os.makedirs(switch_save_path, exist_ok=True)
    results_path = os.path.join(switch_save_path, f"{setting}.jsonl")
    model = None
    if os.path.exists(results_path):
        with open(results_path, "r") as f:
            thinking_results = [json.loads(line) for line in f]
        print("Load thinking results success!")
    else:
        use_thinking = [False] * len(dataset)
        print("Loading LLM model for generation...")
        model = LLM(model=args.llm_model_name, tensor_parallel_size=torch.cuda.device_count(), 
                    gpu_memory_utilization=0.95, dtype=torch.float16)
        print("Building prompts for generation...")
        prompts = []
        tokenizer = AutoTokenizer.from_pretrained(args.llm_model_name, use_auth_token=True)
        for sample, use_think in zip(dataset, use_thinking):
            input_text = build_prompt(sample["instruction"], tokenizer=tokenizer, 
                                    base_model=args.base_model, append_str=args.append_str, 
                                    use_thinking=use_think, probe=False)
            prompts.append(input_text)
        print("Generating thinking answers...")
        completions = generate_answer(model, prompts, temperature=args.temperature)
        print("Evaluating results...")
        answers = [sample["answer"] for sample in dataset]
        if args.data_name == "gpqa_diamond":
            evaluate_func = evaluate_mc
        else:
            evaluate_func = evaluate_math
        eval_results, model_answers, eval_results_summary = evaluate_func(completions=completions, answers=answers)
        token_counts = [len(tokenizer.encode(completion)) for completion in completions]
        print(f"Setting: {setting}")
        print(f"Evaluation Summary: {eval_results_summary}")
        print(f"Avg token count: {sum(token_counts)/len(token_counts)}")
        print(f"Nothink ratio: {sum(use_thinking) / len(use_thinking)}")
        global_id = 0
        thinking_results = []
        with open(results_path, "w") as f:
            for probability, completion, answer, res, model_answer, example, use_think, token_count in zip(
                probabilities, completions, answers, eval_results, model_answers, dataset, use_thinking, token_counts):
                example_copy = example.copy()
                if "id" in example_copy:
                    example_copy.pop("id")
                result_entry = {
                    "probability": float(probability),
                    "token_count": token_count, 
                    "use_nothinking": bool(use_think),
                    "completion": completion,
                    "is_correct": res,
                    "extracted_model_answer": model_answer,
                    "id": f"{global_id}",
                    **example_copy
                }
                thinking_results.append(result_entry)
                f.write(json.dumps(result_entry, default=convert_json) + "\n")
                global_id += 1
        conclude_path = os.path.join(switch_save_path, f"{setting}.txt")
        with open(conclude_path, "w") as f:
            f.write(f"Setting: {setting}\n")
            f.write(f"Evaluation Summary: {eval_results_summary}\n")
            f.write(f"Avg token count: {sum(token_counts)/len(token_counts)}\n")
            f.write(f"Nothink ratio: {sum(use_thinking) / len(use_thinking)}\n")
            f.write(f"Results saved to: {results_path}\n")
    print("=== Stage 1.5: Running nothink Test ===")
    setting = f"{model_name}_{data_name_tmp}_switch_test_threshold0_temp{args.temperature}"
    if args.split is not None:
        setting = f"{model_name}_{data_name_tmp}-{args.split}_switch_test_threshold0_temp{args.temperature}"
    switch_save_path = args.nothink_save_path.format(threshold=0)
    os.makedirs(switch_save_path, exist_ok=True)
    results_path = os.path.join(switch_save_path, f"{setting}.jsonl")
    if os.path.exists(results_path):
        with open(results_path, "r") as f:
            nothinking_results = [json.loads(line) for line in f]
        print("Load nothinking results success!")
    else:    
        use_thinking = [True] * len(dataset)
        print("Loading LLM model for generation...")
        print("Building prompts for generation...")
        prompts = []
        tokenizer = AutoTokenizer.from_pretrained(args.llm_model_name, use_auth_token=True)
        for sample, use_think in zip(dataset, use_thinking):
            input_text = build_prompt(sample["instruction"], tokenizer=tokenizer, 
                                    base_model=args.base_model, append_str=args.append_str, 
                                    use_thinking=use_think, probe=False)
            prompts.append(input_text)
        print("Generating thinking answers...")
        if model is None:
            model = LLM(model=args.llm_model_name, tensor_parallel_size=torch.cuda.device_count(), 
                    gpu_memory_utilization=0.95, dtype=torch.float16)
        completions = generate_answer(model, prompts, temperature=args.temperature)
        print("Evaluating results...")
        answers = [sample["answer"] for sample in dataset]
        if args.data_name == "gpqa_diamond":
            evaluate_func = evaluate_mc
        else:
            evaluate_func = evaluate_math
        eval_results, model_answers, eval_results_summary = evaluate_func(completions=completions, answers=answers)
        token_counts = [len(tokenizer.encode(completion)) for completion in completions]
        model_name = args.llm_model_name.split("/")[-1]
        data_name_tmp = args.data_name 
        if data_name_tmp.endswith(".jsonl"):
            data_name_tmp = data_name_tmp.split("/")[-1][:-6]
        print(f"Setting: {setting}")
        print(f"Evaluation Summary: {eval_results_summary}")
        print(f"Avg token count: {sum(token_counts)/len(token_counts)}")
        print(f"Nothink ratio: {sum(use_thinking) / len(use_thinking)}")
        global_id = 0
        nothinking_results = []
        with open(results_path, "w") as f:
            for probability, completion, answer, res, model_answer, example, use_think, token_count in zip(
                probabilities, completions, answers, eval_results, model_answers, dataset, use_thinking, token_counts):
                example_copy = example.copy()
                if "id" in example_copy:
                    example_copy.pop("id")
                result_entry = {
                    "probability": float(probability),
                    "token_count": token_count, 
                    "use_nothinking": bool(use_think),
                    "completion": completion,
                    "is_correct": res,
                    "extracted_model_answer": model_answer,
                    "id": f"{global_id}",
                    **example_copy
                }
                nothinking_results.append(result_entry)
                f.write(json.dumps(result_entry, default=convert_json) + "\n")
                global_id += 1
        conclude_path = os.path.join(switch_save_path, f"{setting}.txt")
        with open(conclude_path, "w") as f:
            f.write(f"Setting: {setting}\n")
            f.write(f"Evaluation Summary: {eval_results_summary}\n")
            f.write(f"Avg token count: {sum(token_counts)/len(token_counts)}\n")
            f.write(f"Nothink ratio: {sum(use_thinking) / len(use_thinking)}\n")
            f.write(f"Results saved to: {results_path}\n")
    return thinking_results, nothinking_results
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--llm_model_name', type=str, default='DeepSeek-R1-Distill-Qwen-1.5B',
                        help='LLM model used for generating embeddings')
    parser.add_argument('--data_name', type=str, default='math_500',
                        help='Dataset name to load (e.g., gsm8k, math, math_500)')
    parser.add_argument('--split', type=str, default="test", 
                        help='Dataset split (e.g., train, test). Required for gsm8k.')
    parser.add_argument('--debug', action='store_true',
                        help='Run in debug mode (process only first 10 examples)')
    parser.add_argument('--base_model', action='store_true',
                        help='If true, use `Q: A:` as chat template for building prompts')
    parser.add_argument('--append_str', type=str, default=None,
                        help='Optional string to append to the prompt')
    parser.add_argument('--probe_checkpoint_path', type=str, 
                        default='./probe_collection/DeepSeek-R1-Distill-Qwen-1.5B_math-train_best_probe-hs16-bs64-lr0.001-wd0.01-alpha2.0-thres0.5-s42.pt',
                        help='Path to the trained probe model checkpoint')
    parser.add_argument('--probe_model_name', type=str, default='DeepSeek-R1-Distill-Qwen-1.5B',
                        help='Name of the model used for probe (for hidden size lookup)')
    parser.add_argument('--output_size', type=int, default=1,
                        help='Output size for the probe model')
    parser.add_argument('--threshold', type=list, default=[0.81,0.82,0.83,0.84,0.85,0.86,0.87,0.88,0.89],
                        help='Threshold for binary classification (below threshold uses thinking)')
    parser.add_argument('--batch_size', type=int, default=8,
                        help='Batch size for processing')
    parser.add_argument('--switch_save_path', type=str,
                        help='Path to save results')
    parser.add_argument('--probe_save_path', type=str, default='./probe_results/',
                        help='')
    parser.add_argument('--probe_template', type=str, default='<think>huanhang',
                        help='')
    parser.add_argument('--probe_type', type=str, default='aime',
                        help='')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility')
    parser.add_argument("--temperature", type=float, default=0.6,
                        help='Temperature for generation')
    parser.add_argument('--max_examples', type=int, default=-1,
                        help='Maximum number of examples to process (-1 for all)')

    
    args = parser.parse_args()
    args.threshold = [0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,0.91,0.92,0.93,0.94,0.95,0.96,0.97,0.98,0.99] 
    args.threshold = sorted(args.threshold)
    args.input_size = INPUT_SIZE[args.probe_model_name]
    if "aime" in args.probe_type:
        args.probe_checkpoint_path = AIME_PROBE_PATH[args.probe_model_name]
        args.hidden_size = AIME_HIDDEN_SIZE[args.probe_model_name]
    elif "math" in args.probe_type:
        args.probe_checkpoint_path = MATH_PROBE_PATH[args.probe_model_name]
        args.hidden_size = MATH_HIDDEN_SIZE[args.probe_model_name]
    args.results_save_path = os.path.join(args.switch_save_path, f"{args.probe_type.upper()}_PROBE/{args.data_name}/{args.probe_model_name}_{args.probe_type}probe_threshold_tmp{args.temperature}_{args.probe_template}")
    args.results_save_path =  args.results_save_path.replace("threshold", "{threshold}")
    print(f"Switch Results Save Path: {args.results_save_path}")
    args.think_save_path = os.path.join(args.switch_save_path, f"THINK/{args.probe_model_name}_100%think_tmp{args.temperature}")
    print(f"Think Save Path: {args.think_save_path}")
    args.nothink_save_path = os.path.join(args.switch_save_path, f"NOTHINK/{args.probe_model_name}_0%think_tmp{args.temperature}")
    print(f"Nothink Save Path: {args.nothink_save_path}")
    seed_everything(args.seed)
    os.makedirs(args.probe_save_path, exist_ok=True)
    print("Loading dataset...")
    dataset = load_data(args.data_name, split=args.split, debug=args.debug)
    if not dataset:
        print("No data to process. Exiting...")
        return
    
    print(f"Processing {len(dataset)} samples...")
    probabilities = load_probe_probabilities(args)
    if probabilities is None:
        if "diff" in args.probe_type:
            probabilities = compute_diff_probe_probabilities(args, dataset)
        else:
            probabilities = compute_probe_probabilities(args, dataset)
        if probabilities is None:
            print("Failed to compute probe probabilities. Exiting...")
            return
    thinking_results, nothinking_results = run_think(args, dataset, probabilities)
    eval_summary = run_switch_test(args, dataset, probabilities, thinking_results, nothinking_results)
    summary_save_path = os.path.join(args.switch_save_path, f"{args.probe_type.upper()}_PROBE/{args.data_name}/SUMMARY/{args.probe_model_name}_{args.probe_type}probe_tmp{args.temperature}_{args.probe_template}")
    os.makedirs(summary_save_path, exist_ok=True)
    df = pd.DataFrame(eval_summary[::-1])
    df.to_csv(os.path.join(summary_save_path, "summary.csv"), index=False, encoding='utf-8')
    print("Switch test completed successfully!")
    print(f"Final evaluation summary: {eval_summary}")

if __name__ == '__main__':
    main()
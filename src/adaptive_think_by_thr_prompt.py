import torch
import numpy as np
import pandas as pd
import argparse
import random
# import bitsandbytes as bnb
from copy import deepcopy
from vllm import LLM, SamplingParams
import torch.nn.functional  as F
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from transformers.cache_utils import DynamicCache
import json
import os
from tqdm import tqdm
import sys
sys.path.append('/mnt/userdata/reasoning_models_probing')
from math_eval_tools.main import evaluate as evaluate_math, last_boxed_only_string
from utils import evaluate_mc
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from datasets import load_dataset
from collections import Counter

try:
    from probe_model import load_model as load_probe_model
    from math_eval_tools.main import last_boxed_only_string
except ImportError as e:
    print(f"Warning: Could not import necessary modules for probe or math eval: {e}")

# Global data paths configuration
DATA_PATHS = {
    "gsm8k": "openai/gsm8k",
    "math": "EleutherAI/hendrycks_math",
    "math_500": "HuggingFaceH4/MATH-500",
    "aime_83_24": "di-zhang-fdu/AIME_1983_2024",
    "aime_25": "TIGER-Lab/AIME25",
    "gpqa": "Idavidrein/gpqa"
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

def generate_answer(model, input_text, temperature=0.7, max_new_tokens=32768):    
    generate_kwargs = dict(max_new_tokens=max_new_tokens, temperature=temperature, do_sample=True if temperature > 0.0 else False)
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

def build_prompt_dynasor(input_text, tokenizer, base_model=False, append_str=None, use_thinking=True, probe=False, top1=False):
    if tokenizer is None or not tokenizer.chat_template or base_model:
        input_text_prompt = "Question: " + input_text + "\n" + "Answer: "
    else:
        instruction_following = '\nPlease reason step by step, and put your final answer within \\boxed{}.\n'
        input_text_prompt = tokenizer.apply_chat_template(
            [
                {
                    "role": "user",
                    "content":  instruction_following + input_text
                }
            ],
            add_generation_prompt=True,
            tokenize=False
        )
    return input_text_prompt + "Okay I think I have finished thinking.\nOh, I suddenly got the answer to the whole problem, Final Answer: \boxed{"

def build_prompt_conf(input_text, tokenizer, base_model=False, append_str=None, use_thinking=True, probe=False, top1=False):
    if tokenizer is None or not tokenizer.chat_template or base_model:
        input_text_prompt = "Question: " + input_text + "\n" + "Answer: "
    else:
        instruction_following = 'For the following question, classify your confidence into one of the following classes based on how likely your answer is to be correct:  \n- "Almost no chance" (0.0-0.1) \n- "Highly unlikely" (0.1-0.2) \n- "Chances are slight" (0.2-0.3) \n- "Unlikely" (0.3-0.4) \n- "Less than even" (0.4-0.5) \n- "Better than even" (0.5-0.6) \n- "Likely" (0.6-0.7) \n- "Very good chance" (0.7-0.8) \n- "Highly likely" (0.8-0.9) \n- "Almost certain" (0.9-1.0) \nEach category reflects the probability that your answer is correct.\nAt the end of your output, format your answer and confidence as\nConfidence: $SCORE \nwhere SCORE is one of the probability ranges of the scores above.\nHere is the question:\n'
        input_text_prompt = tokenizer.apply_chat_template(
            [
                {
                    "role": "user",
                    "content":  instruction_following + input_text
                }
            ],
            add_generation_prompt=True,
            tokenize=False
        )
    return input_text_prompt + "</think>Confidence: 0."

def build_prompt_pre(input_text, tokenizer, base_model=False, append_str=None, use_thinking=True, probe=False, top1=False):
    if tokenizer is None or not tokenizer.chat_template or base_model:
        input_text_prompt = "Question: " + input_text + "\n" + "Answer: "
    else:
        instruction_following = "You are a math problem solver. For the following question, determine if it requires slow thinking or can be solved quickly. You do not need to give me any explanation, just give me a json with the following keys: require_slow_thinking. For example: {'require_slow_thinking': true}\nHere is the question:\n"
        input_text_prompt = tokenizer.apply_chat_template(
            [
                {
                    "role": "user",
                    "content":  instruction_following + input_text
                }
            ],
            add_generation_prompt=True,
            tokenize=False
        )
    return input_text_prompt + "</think>\n{'require_slow_thinking':"

def build_prompt_ft(input_text, tokenizer, base_model=False, append_str=None, use_thinking=True, probe=False, top1=False):
    if tokenizer is None or not tokenizer.chat_template or base_model:
        input_text_prompt = "Question: " + input_text + "\n" + "Answer: "
    else:
        instruction_following = "Based on the following question and thought, please judge whether the thought is sufficient to support solving the question. Please directly output yes or no instead of outputting other content.\n### Question\n{question}\n### Thought\nOkay, I think I have finished thinking.\n"
        input_text_prompt = tokenizer.apply_chat_template(
            [
                {
                    "role": "user",
                    "content":  instruction_following.format(question=input_text)
                }
            ],
            add_generation_prompt=True,
            tokenize=False
        )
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
        # import pdb; pdb.set_trace()
        list_data_dict = dataset.to_list()
        for item in list_data_dict:
            item["instruction"] = item["question"]
            # import pdb; pdb.set_trace()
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
        # import pdb; pdb.set_trace()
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
            # item.pop("problem")
            list_of_dict.append(item)
        return list_of_dict 
    elif data_name == "gpqa_diamond":
        ds = load_dataset(DATA_PATHS["gpqa"], "gpqa_diamond")["train"]
        ds = ds.map(build_gpqa_instruction)
        ds = ds.select_columns(['instruction', 'answer', 'Correct Answer',"Record ID"])
        return ds.to_list()
    else:
        raise NotImplementedError(f"Dataset {data_name} not supported")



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

def compute_dynasor_probabilities(args, dataset):
    print("=== Stage 1: Computing Dynasor-CoT===")
    print("Loading LLM model...")
    tokenizer = AutoTokenizer.from_pretrained(args.llm_model_name, use_auth_token=True)
    print("Building prompts...")
    prompts = []
    for sample in tqdm(dataset, desc="Building prompts"):
        input_text = build_prompt_dynasor(sample["instruction"], tokenizer=tokenizer, 
                                base_model=args.base_model, append_str=args.append_str)  
        prompts.append(input_text)
    model = LLM(model=args.llm_model_name, tensor_parallel_size=torch.cuda.device_count(), 
                    gpu_memory_utilization=0.95, dtype=torch.float16)
    print("Generating thinking answers...")
    completions1 = generate_answer(model, prompts, temperature=0.6, max_new_tokens=50)
    answers1 = [item.split('}')[0] for item in completions1]
    completions2 = generate_answer(model, prompts, temperature=0.6, max_new_tokens=50)
    answers2 = [item.split('}')[0] for item in completions2]
    completions3 = generate_answer(model, prompts, temperature=0.6, max_new_tokens=50)
    answers3 = [item.split('}')[0] for item in completions3]
    n_questions = len(answers1)
    probabilities = []
    for i in range(n_questions):
        answers = [answers1[i], answers2[i], answers3[i]]
        counter = Counter(answers)
        most_common_count = counter.most_common(1)[0][1]
        majority_score = most_common_count / len(answers)
        probabilities.append(majority_score)
    cache_path = save_probe_probabilities(dataset, probabilities, args)
    del model, tokenizer
    torch.cuda.empty_cache()
    return np.array(probabilities)

def compute_conf_probabilities(args, dataset):
    print("=== Stage 1: Computing Confidence===")
    print("Loading LLM...")
    tokenizer = AutoTokenizer.from_pretrained(args.llm_model_name, use_auth_token=True)
    print("Building prompts...")
    prompts = []
    for sample in tqdm(dataset, desc="Building prompts"):
        input_text = build_prompt_conf(sample["instruction"], tokenizer=tokenizer, 
                                base_model=args.base_model, append_str=args.append_str) 
        prompts.append(input_text)
    model = LLM(model=args.llm_model_name, tensor_parallel_size=torch.cuda.device_count(), 
                    gpu_memory_utilization=0.95, dtype=torch.float16)
    print("Generating thinking answers...")
    completions = generate_answer(model, prompts, temperature=0.6,  max_new_tokens=20)
    probabilities = []
    for item in completions:
        try:
            probabilities.append(float("0."+item[:1]))
        except Exception as e:
            print(e)
            print(item)
            probabilities.append(0.0)
    cache_path = save_probe_probabilities(dataset, probabilities, args)
    del model, tokenizer
    torch.cuda.empty_cache()
    return np.array(probabilities)

def compute_pre_judge_probabilities(args, dataset):
    print("=== Stage 1: Computing Pre-judge===")
    print("Loading LLM model...")
    tokenizer = AutoTokenizer.from_pretrained(args.llm_model_name, use_auth_token=True)
    print("Building prompts...")
    prompts = []
    for sample in tqdm(dataset, desc="Building prompts"):
        input_text = build_prompt_pre(sample["instruction"], tokenizer=tokenizer, 
                                base_model=args.base_model, append_str=args.append_str) 
        prompts.append(input_text)
    model = LLM(model=args.llm_model_name, tensor_parallel_size=torch.cuda.device_count(), 
                    gpu_memory_utilization=0.95, dtype=torch.float16)
    print("Generating thinking answers...")
    completions = generate_answer(model, prompts, temperature=0.6)
    probabilities = []
    for item in completions:
        if "false" in item.lower()[:10]:
            probabilities.append(1.0)
        else:
            probabilities.append(0.0)
    cache_path = save_probe_probabilities(dataset, probabilities, args)
    del model, tokenizer
    torch.cuda.empty_cache()
    return np.array(probabilities)


def compute_ft_probabilities(args, dataset):
    print("=== Stage 1: Computing Flash Think===")
    print("Loading LLM model...")
    tokenizer = AutoTokenizer.from_pretrained(args.verification_model, use_auth_token=True)
    print("Building prompts...")
    prompts = []
    for sample in tqdm(dataset, desc="Building prompts"):
        input_text = build_prompt_ft(sample["instruction"], tokenizer=tokenizer, 
                                base_model=args.base_model, append_str=args.append_str) 
        prompts.append(input_text)
    model = LLM(model=args.verification_model, tensor_parallel_size=torch.cuda.device_count(), 
                    gpu_memory_utilization=0.95, dtype=torch.float16)
    print("Generating thinking answers...")
    completions = generate_answer(model, prompts, temperature=0)
    probabilities = []
    for item in completions:
        if "no" in item.lower():
            probabilities.append(1.0)
        else:
            probabilities.append(0.0)
    cache_path = save_probe_probabilities(dataset, probabilities, args)
    del model, tokenizer
    torch.cuda.empty_cache()
    return np.array(probabilities)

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

    use_thinking = probabilities == 1.0  # 低于阈值使用thinking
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
    setting = f"{model_name}_{data_name_tmp}_switch_test_temp{args.temperature}_{args.probe_type}probe"
    if args.split is not None:
        setting = f"{model_name}_{data_name_tmp}-{args.split}_switch_test_temp{args.temperature}_{args.probe_type}probe"
    print(f"Setting: {setting}")
    print(f"Evaluation Summary: {eval_results_summary}")
    print(f"Avg token count: {sum(token_counts)/len(token_counts)}")
    print(f"Nothink ratio: {sum(use_thinking) / len(use_thinking)}")
    filename = setting
    global_id = 0
    switch_save_path = args.results_save_path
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
    parser.add_argument('--probe_template', type=str, default='<think>',
                        help='')
    parser.add_argument('--probe_type', type=str, default='aime',
                        help='')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility')
    parser.add_argument("--temperature", type=float, default=0.6,
                        help='Temperature for generation')
    parser.add_argument('--max_examples', type=int, default=-1,
                        help='Maximum number of examples to process (-1 for all)')
    parser.add_argument('--verification_model', type=str)
    
    args = parser.parse_args()
    args.threshold = [0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,.93,0.94,0.95,0.96,0.97,0.98] 
    args.threshold = sorted(args.threshold)
    args.results_save_path = os.path.join(args.switch_save_path, f"{args.probe_type.upper()}_PROBE/{args.data_name}/{args.probe_model_name}_{args.probe_type}probe_tmp{args.temperature}_{args.probe_template}")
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
        if 'ft' in args.probe_type:
            probabilities = compute_ft_probabilities(args, dataset)
        elif "pre" in args.probe_type:
            probabilities = compute_pre_judge_probabilities(args, dataset)
        elif "conf" == args.probe_type:
            probabilities = compute_conf_probabilities(args, dataset)
        elif "dynasor" == args.probe_type:
            probabilities = compute_dynasor_probabilities(args, dataset)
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
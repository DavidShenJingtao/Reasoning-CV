import re
import json
import os
from pathlib import Path
from vllm import LLM, SamplingParams


MAX_MODEL_LEN = 4000
COMPLETION_RESERVE = 600


def _token_count(tokenizer, text):
    try:
        return len(tokenizer.encode(text, add_special_tokens=False))
    except TypeError:
        return len(tokenizer.encode(text))


def truncate_context_if_needed(tokenizer, full_prompt, context, max_model_len, completion_reserve):
    prompt_limit = max_model_len - completion_reserve
    original_token_count = _token_count(tokenizer, full_prompt)
    if original_token_count <= prompt_limit:
        return context
    if not context:
        return context

    truncation_ratio = prompt_limit / original_token_count
    truncated_char_count = max(1, int(len(context) * truncation_ratio * 0.95))
    truncated_context = context[:truncated_char_count]
    truncated_prompt = full_prompt.replace(context, truncated_context, 1)

    while _token_count(tokenizer, truncated_prompt) > prompt_limit and truncated_char_count > 1:
        truncated_char_count = max(1, int(truncated_char_count * 0.95))
        truncated_context = context[:truncated_char_count]
        truncated_prompt = full_prompt.replace(context, truncated_context, 1)

    return truncated_context


def apply_prompt_length_safety(tokenizer, prompt, context, file_name, row_index, results_dir):
    truncated_context = truncate_context_if_needed(
        tokenizer,
        prompt,
        context,
        MAX_MODEL_LEN,
        COMPLETION_RESERVE,
    )
    if truncated_context == context:
        return prompt

    original_token_count = _token_count(tokenizer, prompt)
    truncated_prompt = prompt.replace(context, truncated_context, 1)
    truncated_token_count = _token_count(tokenizer, truncated_prompt)
    log_path = results_dir / f"{file_name}-truncation-log.txt"
    with open(log_path, "a", encoding="utf-8") as log_file:
        log_file.write(
            f"file_name={file_name}\trow_index={row_index}\t"
            f"original_tokens={original_token_count}\ttruncated_tokens={truncated_token_count}\n"
        )
    return truncated_prompt


def should_skip_completed_output(output_path, expected_rows):
    if not output_path.exists():
        return False

    with open(output_path, "r", encoding="utf-8") as file:
        existing_rows = sum(1 for _ in file)

    if existing_rows == expected_rows:
        print(f"Skipping {output_path.name}: already complete ({existing_rows}/{expected_rows} rows).")
        return True

    print(
        f"Reprocessing {output_path.name}: existing output has {existing_rows}/{expected_rows} rows; "
        "deleting partial or mismatched file."
    )
    output_path.unlink()
    return False


if __name__ == "__main__":
    model_name = os.environ.get("REASONING_CV_MODEL_NAME", "guide-r2")
    model_path = os.environ.get("REASONING_CV_MODEL_PATH", f"************************************/reasoner-{model_name}")
    results_dir = Path(os.environ.get("REASONING_CV_RESULTS_DIR", "."))
    results_dir.mkdir(parents=True, exist_ok=True)
    vllm_model = LLM(model=model_path, gpu_memory_utilization=0.90, max_model_len=MAX_MODEL_LEN, max_num_seqs=64)
    tokenizer = vllm_model.get_tokenizer()
    sampling_params = SamplingParams(temperature=0., top_p=1., max_tokens=4000)
    for file_name in ['FEVEROUS','HOVER','Open_FEVEROUS','Open_HOVER','LLM-AggreFact_test']:
        file_path = f'testset/{file_name}.json'

        data = []
        # Open the file and read line by line
        with open(file_path, 'r', encoding='utf-8') as file:
            raw_data = json.load(file)
        for item in raw_data:
            data.append(item)
        output_path = results_dir / f'{file_name}-llama3-8b-nei-{model_name}.txt'
        if should_skip_completed_output(output_path, len(data)):
            continue
        prompt_list = []
        for now in range(len(data)):
            # Now `data` contains all the JSON objects from the file
            context = data[now]['evidence']
            prompt_judge1 = f'''<|begin_of_text|><|start_header_id|>user<|end_header_id|>

Task: Validate the following claim using the provided context.
Your goal is to determine whether the claim can be supported by the context. Choose between "support" or "refute".

Instructions:
1. Analyze the claim step by step, verifying each crucial component in the claim as they appear.
2. Structure your reasoning on crucial components in the claim in detailed steps, from 1 to a maximum of 10. Make sure each step is the smallest possible logical unit necessary for validation.
3. Ensure that your reasoning correlates consistently with your conclusion. Use "##" to format each step clearly, e.g., "## Reasoning Step 1".
4. Finally, conclude with either "support" or "refute" enclosed in a pair of curly braces, noting the overall judgment regarding the claim.

Context: {context}

Claim: {data[now]['claim']}
<|eot_id|><|start_header_id|>assistant<|end_header_id|>

'''
            prompt_judge1 = apply_prompt_length_safety(
                tokenizer, prompt_judge1, context, file_name, now, results_dir
            )
            prompt_list.append(prompt_judge1)
        outputs = vllm_model.generate(prompt_list, sampling_params)
        for i, output in enumerate(outputs):
            prompt = output.prompt
            generated_text = output.outputs[0].text
            match = re.findall(r'\{([^{}]*)\}', generated_text)
            with open(output_path, 'a') as file:
                # Append new content to the file
                file.write(f'{match}\n')
    for file_name in ['Healthver_test','Open_Healthver_test', 'Scifact_dev','Scifact_train', 'VitaminC_dev','VitaminC_test']:
        file_path = f'testset/{file_name}.json'

        data = []
        # Open the file and read line by line
        with open(file_path, 'r', encoding='utf-8') as file:
            raw_data = json.load(file)
        for item in raw_data:
            data.append(item)
        output_path = results_dir / f'{file_name}-llama3-8b-nei-{model_name}.txt'
        if should_skip_completed_output(output_path, len(data)):
            continue
        prompt_list = []
        for now in range(len(data)):
            # Now `data` contains all the JSON objects from the file
            context = data[now]['evidence']
            prompt_judge1 = f'''<|begin_of_text|><|start_header_id|>user<|end_header_id|>

Task: Validate the following claim using the provided context. 
Your goal is to determine whether the claim can be supported with the context. Choose between "support", "refute", or "not enough information".

Instructions:
1. Analyze the claim step by step, verifying each crucial component in the claim as they appear.
2. Structure your reasoning on crucial components in the claim in detailed steps, from 1 to a maximum of 10. Make sure each step is the smallest possible logical unit necessary for validation.
3. Ensure that your reasoning correlates consistently with your conclusion. Use "##" to format each step clearly, e.g., "## Reasoning Step 1".
4. Finally, conclude with "support", "refute", or "not enough information" enclosed in a pair of curly braces, noting the overall judgment regarding the claim.

Context: {context}

Claim: {data[now]['claim']}
<|eot_id|><|start_header_id|>assistant<|end_header_id|>

'''
            prompt_judge1 = apply_prompt_length_safety(
                tokenizer, prompt_judge1, context, file_name, now, results_dir
            )
            prompt_list.append(prompt_judge1)
        outputs = vllm_model.generate(prompt_list, sampling_params)
        for i, output in enumerate(outputs):
            prompt = output.prompt
            generated_text = output.outputs[0].text
            match = re.findall(r'\{([^{}]*)\}', generated_text)
            with open(output_path, 'a') as file:
                # Append new content to the file
                file.write(f'{match}\n')

    for file_name in ['Healthver_test','Open_Healthver_test', 'Scifact_dev','Scifact_train', 'VitaminC_dev','VitaminC_test']:
        file_path = f'testset/{file_name}.json'

        data = []
        # Open the file and read line by line
        with open(file_path, 'r', encoding='utf-8') as file:
            raw_data = json.load(file)
        for item in raw_data:
            data.append(item)
        output_path = results_dir / f'{file_name}-llama3-8b-wo-nei-{model_name}.txt'
        if should_skip_completed_output(output_path, len(data)):
            continue
        prompt_list = []
        for now in range(len(data)):
            # Now `data` contains all the JSON objects from the file
            context = data[now]['evidence']
            prompt_judge1 = f'''<|begin_of_text|><|start_header_id|>user<|end_header_id|>

Task: Validate the following claim using the provided context.
Your goal is to determine whether the claim can be supported by the context. Choose between "support" or "refute".

Instructions:
1. Analyze the claim step by step, verifying each crucial component in the claim as they appear.
2. Structure your reasoning on crucial components in the claim in detailed steps, from 1 to a maximum of 10. Make sure each step is the smallest possible logical unit necessary for validation.
3. Ensure that your reasoning correlates consistently with your conclusion. Use "##" to format each step clearly, e.g., "## Reasoning Step 1".
4. Finally, conclude with either "support" or "refute" enclosed in a pair of curly braces, noting the overall judgment regarding the claim.

Context: {context}

Claim: {data[now]['claim']}
<|eot_id|><|start_header_id|>assistant<|end_header_id|>

'''
            prompt_judge1 = apply_prompt_length_safety(
                tokenizer, prompt_judge1, context, file_name, now, results_dir
            )
            prompt_list.append(prompt_judge1)
        outputs = vllm_model.generate(prompt_list, sampling_params)
        for i, output in enumerate(outputs):
            prompt = output.prompt
            generated_text = output.outputs[0].text
            match = re.findall(r'\{([^{}]*)\}', generated_text)
            with open(output_path, 'a') as file:
                # Append new content to the file
                file.write(f'{match}\n')

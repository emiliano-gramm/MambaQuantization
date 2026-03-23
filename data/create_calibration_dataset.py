import os

from transformers import AutoTokenizer
import datasets


CAL_PATH = "data/calibration/"

def createCalDataset(force_run=False):
    if not force_run and os.path.exists(CAL_PATH):
        tokenized_subset = datasets.load_from_disk(CAL_PATH)
    else:
        datasets.utils.logging.set_verbosity_info()

        tokenizer = AutoTokenizer.from_pretrained("state-spaces/mamba-130m-hf") # Tokenizer
        # Mamba usually lacks a chat template. Let's add a standard ChatML one:
        tokenizer.chat_template = "{% for message in messages %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n'}}{% endfor %}"
        tokenizer.pad_token = tokenizer.eos_token # Mamba needs a pad token for batching

        #SFT consists of 25 datasets. The total mix consists of 3.4 million rows of text data to train/test model
        ds = datasets.load_dataset("HuggingFaceTB/smoltalk2", "SFT")
        ds = datasets.interleave_datasets(list(ds.values()))

        ds = ds.shuffle(seed=42)

        subset = ds.select(range(512))

        def process_fn(example):
            text = tokenizer.apply_chat_template(
                example["messages"],
                tokenize=False,
            )

            tokenized = tokenizer(
                text,
                truncation=True,
                max_length=1024,
                padding="max_length",
            )

            return tokenized

        tokenized_subset = subset.map(process_fn)

        tokenized_subset.save_to_disk(CAL_PATH)
    
    return tokenized_subset.select_columns(["input_ids", "attention_mask"])

if __name__ == "__main__":
    tokenized_subset = createCalDataset()
    print(tokenized_subset[0].keys())
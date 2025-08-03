from datasets import load_dataset
import pandas as pd

# Load from Hugging Face
dataset = load_dataset("banking77")
label_names = dataset["train"].features["label"].names

def convert(split):
    return pd.DataFrame({
        "text": split["text"],
        "label_id": split["label"],
        "label": [label_names[i] for i in split["label"]]
    })

train_df = convert(dataset["train"])
test_df = convert(dataset["test"])

train_df.to_csv("data/banking77_train.csv", index=False)
test_df.to_csv("data/banking77_test.csv", index=False)

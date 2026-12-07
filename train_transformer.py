
import argparse

import numpy as np
import torch
from datasets import Dataset
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, Trainer, TrainingArguments, set_seed)

import config
from data_utils import (compute_metrics, load_isot, log_result,
                        save_confusion_matrix, split_data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=config.TRANSFORMER_NAME)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max_len", type=int, default=config.MAX_LEN)
    ap.add_argument("--sample", type=int, default=0, help="use only N training rows (fast test)")
    args = ap.parse_args()

    set_seed(config.SEED)
    train, val, test = split_data(load_isot())
    if args.sample:
        train = train.sample(min(args.sample, len(train)), random_state=config.SEED)
        val = val.sample(min(args.sample // 4 + 1, len(val)), random_state=config.SEED)
    print(f"train {len(train)} | val {len(val)} | test {len(test)} | device cuda={torch.cuda.is_available()}")

    tokenizer = AutoTokenizer.from_pretrained(args.model)

    def to_hf(df):
        ds = Dataset.from_pandas(df[["text", "label"]].rename(columns={"label": "labels"}),
                                 preserve_index=False)
        return ds.map(lambda b: tokenizer(b["text"], truncation=True, max_length=args.max_len),
                      batched=True, remove_columns=["text"])

    hf_train, hf_val, hf_test = to_hf(train), to_hf(val), to_hf(test)

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=2, id2label=config.LABELS,
        label2id={v: k for k, v in config.LABELS.items()})

    def hf_metrics(eval_pred):
        logits, labels = eval_pred
        return compute_metrics(labels, np.argmax(logits, axis=-1))

    training_args = TrainingArguments(
        output_dir=str(config.MODELS_DIR / "transformer_checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2,
        learning_rate=args.lr,
        weight_decay=0.01,
        warmup_steps=0.1,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        fp16=torch.cuda.is_available(),
        logging_steps=50,
        report_to="none",
        seed=config.SEED,
    )
    trainer = Trainer(model=model, args=training_args, train_dataset=hf_train,
                      eval_dataset=hf_val, data_collator=DataCollatorWithPadding(tokenizer),
                      compute_metrics=hf_metrics)
    trainer.train()

    out = trainer.predict(hf_test)
    probs = torch.softmax(torch.tensor(out.predictions), dim=-1).numpy()[:, 1]
    pred = (probs >= 0.5).astype(int)
    name = args.model.split("/")[-1]
    metrics = compute_metrics(test["label"], pred, probs)
    log_result("in_domain", name, "isot_train", "isot_test", metrics)
    save_confusion_matrix(test["label"], pred, f"{name} (ISOT test)",
                          config.RESULTS_DIR / f"cm_transformer_{name}.png")

    save_dir = config.MODELS_DIR / "transformer"
    trainer.save_model(str(save_dir))
    tokenizer.save_pretrained(str(save_dir))
    print(f"Saved model to {save_dir}")


if __name__ == "__main__":
    main()

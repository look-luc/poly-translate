import os

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

from src.data.data import build_all_splits, get_data
from src.model.model import System


def make_collate_fn(system: System, max_length: int = 512, ignore_idx: int = -100):
    tokenizer = getattr(system.llm_processor, "tokenizer", system.llm_processor)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    embed_layer = system.llm_model.get_input_embeddings()
    embed_device = embed_layer.weight.device

    def collate_fn(batch: list[dict]) -> dict[str, torch.Tensor]:
        prefix_id_list: list[torch.Tensor] = []
        target_id_list: list[torch.Tensor] = []

        for item in batch:
            prompt = f"[{item['source']} | {item['language']}] "
            target = item["text"]

            p_ids = tokenizer(
                prompt, truncation=True, max_length=max_length // 2, add_special_tokens=True
            )["input_ids"]
            t_ids = tokenizer(
                target, truncation=True, max_length=max_length // 2, add_special_tokens=False
            )["input_ids"]
            if not t_ids:
                t_ids = [tokenizer.eos_token_id]

            prefix_id_list.append(torch.tensor(p_ids, dtype=torch.long))
            target_id_list.append(torch.tensor(t_ids, dtype=torch.long))

        padded_prefix = pad_sequence(
            prefix_id_list, batch_first=True, padding_value=tokenizer.pad_token_id
        )
        prefix_mask = (padded_prefix != tokenizer.pad_token_id).long()

        padded_target = pad_sequence(
            target_id_list, batch_first=True, padding_value=tokenizer.pad_token_id
        )
        label_mask = (padded_target != tokenizer.pad_token_id).long()

        with torch.no_grad():
            prefix_embeds = embed_layer(padded_prefix.to(embed_device)).detach().cpu()
            target_embeds = embed_layer(padded_target.to(embed_device)).detach().cpu()

        split_types = [item.get("split_type", "") for item in batch]

        return {
            "split_type": split_types,
            "prefix_embeds": prefix_embeds,
            "prefix_mask": prefix_mask,
            "target_embeds": target_embeds,
            "target_ids": padded_target,
            "label_mask": label_mask,
        }

    return collate_fn

def main(train:bool, eval_after:bool) -> None:
    raw_data = get_data(streaming=True)
    train_splits, eval_splits = build_all_splits(raw_data, eval_ratio_size=0.2, seed=42)

    system = System()
    collate_fn = make_collate_fn(system)

    batch_size = 32
    train_loaders = {
        split_name: DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
        for split_name, ds in train_splits.items()
    }
    eval_loaders = {
        split_name: DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
        for split_name, ds in eval_splits.items()
    }

    output_dir = os.environ.get("PERSISTENT_OUTPUT_DIR", os.environ.get("LOCAL_OUTPUT_DIR", "./outputs"))
    os.makedirs(output_dir, exist_ok=True)

    if train:
        system.train(
            data=train_loaders,
            eval_loaders=None,
            eval_every_epoch=False,
        )

    if eval_after:
        metrics = system.run_eval(
            eval_loaders=eval_loaders,
            max_batches_per_split=200,
            save_path=os.path.join(output_dir, "final_eval_metrics.json"),
        )
        print("Eval metrics:", metrics)

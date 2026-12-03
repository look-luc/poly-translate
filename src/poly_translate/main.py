import torch
from data_2 import get_data
from torch.nn.utils.rnn import pad_sequence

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

        return {
            "prefix_embeds": prefix_embeds,
            "prefix_mask": prefix_mask,
            "target_embeds": target_embeds,
            "target_ids": padded_target,
            "label_mask": label_mask,
        }

    return collate_fn

def main(train:bool=True):
    if train:
        system = System()
        stream_ds = get_data(streaming=True).shuffle(buffer_size=10_000, seed=42)
        collate_fn = make_collate_fn(system)

        loader = DataLoader(stream_ds, batch_size=8, collate_fn=collate_fn)
        system.train(loader)

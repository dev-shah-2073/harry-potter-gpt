import torch
import tiktoken
from torch.utils.data import Dataset, DataLoader

class GPT_Dataset(Dataset):
    def __init__(self, raw_txt, tokenizer=tiktoken.get_encoding("gpt2"),
                 max_length=1024, stride=768):

        self.input_ids = []
        self.target_ids = []


        token_ids = tokenizer.encode(raw_txt, allowed_special={"<|endoftext|>"})

        for i in range(0, len(token_ids) - max_length, stride):
            input = token_ids[i:i+max_length]
            target = token_ids[i+1:i+max_length + 1]

            self.input_ids.append(torch.tensor(input))
            self.target_ids.append(torch.tensor(target))

        print(f"Length of data : {len(self.input_ids)}")

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return self.input_ids[idx], self.target_ids[idx]

def get_dataloader(txt, batch_size=8, max_length=1024, stride=768,
                          shuffle=True, drop_last=True, num_workers=2):

    tokenizer = tiktoken.get_encoding("gpt2")

    dataset = GPT_Dataset(txt, tokenizer, max_length, stride)

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers,
        pin_memory=True
    )

    print(f"Number of iterations : {int(dataset.__len__() / batch_size)}")

    return dataloader
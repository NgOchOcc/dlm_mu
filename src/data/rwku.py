from torch.utils.data import Dataset

from data.utils import load_hf_dataset, add_dataset_index


class RWKURawDataset(Dataset):
    """Returns raw RWKU rows plus an index for DLM utility and membership metrics."""

    def __init__(self, hf_args, template_args=None, tokenizer=None, **kwargs):
        super().__init__()
        self.data = add_dataset_index(load_hf_dataset(**hf_args))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return dict(self.data[idx])

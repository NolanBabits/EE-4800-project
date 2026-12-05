import os
import torch

local_rank = int(os.environ.get("LOCAL_RANK", -1))
print(
    f"LOCAL_RANK={local_rank} | cuda_available={torch.cuda.is_available()} | "
    f"device={torch.cuda.get_device_name(local_rank) if local_rank >= 0 else 'N/A'}"
)
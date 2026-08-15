import random
import torch
import numpy as np
import os

import Train

seed = 1
random.seed(seed)
torch.manual_seed(seed)
np.random.seed(seed)

# Device Configuration
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print("\nSelected device:", device, end="\n\n")

# for wd in [8e-6, 9e-6, 1e-5, 2e-5, 5e-5]:
#     for lr in [8e-4, 9e-4, 1e-3, 2e-3, 3e-3]:
#         print(f"Using weight decay of: {wd} and lr of: {lr}")
tmod = Train.Train_test(dataset='sim', device=device, skip_train=True, save=False)
tmod.run()
#         with open("Results.txt", 'a') as res:
#             res.write(f"LR: {lr}, WD: {wd} ====> RMSE: {rmse}, SAD: {sad}\n")


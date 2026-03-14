import os
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ['CUDA_VISIBLE_DEVICES'] = '0, 1, 2, 3, 4, 5, 6, 7'
# print("all cuda:", os.environ['CUDA_VISIBLE_DEVICES'])
# apt-get install nvidia-modprobe

import logging, warnings
warnings.filterwarnings('ignore')
# logging.basicConfig(level=logging.INFO, format="%(asctime)s-%(levelname)s: %(message)s")      # show tf shell logs

import random, numpy, torch
seed_id = 0
random.seed(seed_id)
numpy.random.seed(seed_id)
torch.manual_seed(seed_id)


""" basic class: Args """
class Args():
    def __init__(self, shell_args=None):
        self.DEVICE = self.get_device(shell_args.cuda_id)

    def show_args(self):
        print(self.__class__.__name__+":")
        for k, v in self.__dict__.items():
            print("\t"+k, ":", v)

    def get_device(self, cuda_id):
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed_id)
            return torch.device("cuda:"+cuda_id)
        else:
            return torch.device("cpu")


if __name__ == "__main__":
    pass


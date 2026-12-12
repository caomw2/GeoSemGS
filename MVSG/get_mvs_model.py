from .GCMVSNet.models.GCMVSNet import GCMVSNet
from .utils import DotDict
import yaml
import os
import torch

current_dir = os.path.dirname(os.path.abspath(__file__))
yaml_path = os.path.join(current_dir, 'config.yaml')

def get_gcmvs_model(name='GCMVSNet'):
    with open(yaml_path, 'r') as file:
        config = yaml.safe_load(file)
    args = DotDict(config[name])
    mvs = globals()[name](args).cuda()
    print('successfully building {} model !'.format(name))
    checkpoint = torch.load(args.ckpt_path, map_location="cpu") 
    mvs.load_state_dict(checkpoint["model"])
    print('load pretrained model from {}'.format(args.ckpt_path))
    return mvs

def get_mvs_model(name=None):
    with open(yaml_path, 'r') as file:
        config = yaml.safe_load(file)
    args = DotDict(config)
    if name is not None:
        args.mvs_model = name
    if args.mvs_model == "gcmvsnet":
        return get_gcmvs_model()



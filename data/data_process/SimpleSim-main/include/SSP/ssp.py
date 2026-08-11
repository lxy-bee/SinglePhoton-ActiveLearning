# The test file for network
# import numpy as np
import torch

# import torch.nn as nn
# import os
# import sys
# from glob import glob

from .models import SSPINet
import numpy as np
import time
import spconv.pytorch as spconv

C = 3e8


def init_model(device = 'cuda:0'):
    ssunet1 = SSPINet.SSUnetDenoiser()
    # ssunet1.cuda()
    ssunet1.to(device)
    ssunet1.eval()

    signal_dilation = SSPINet.SignalDilation()
    # signal_dilation.cuda()
    signal_dilation.to(device)
    signal_dilation.eval()

    ssunet2 = SSPINet.SSUnetDepthEstimator()
    # ssunet2.cuda()
    ssunet2.to(device)
    ssunet2.eval()

    # *******************************************************************************************
    ckpt = torch.load("./include/SSP/preTrain/ssunet1.pth",weights_only=True)
    model_dict = ssunet1.state_dict()

    try:
        ckpt_dict = ckpt["state_dict"]
    except KeyError:
        print(
            "Key error loading state_dict from checkpoint; assuming checkpoint contains only the state_dict"
        )
        ckpt_dict = ckpt

    # to update the model using the pretrained models
    for key_iter, k in enumerate(ckpt_dict.keys()):
        model_dict.update({k: ckpt_dict[k]})

    ssunet1.load_state_dict(model_dict)

    # **************************************************************************************************************
    ckpt = torch.load("./include/SSP/preTrain/ssunet2.pth",weights_only=True)
    model_dict = ssunet2.state_dict()

    try:
        ckpt_dict = ckpt["state_dict"]
    except KeyError:
        print(
            "Key error loading state_dict from checkpoint; assuming checkpoint contains only the state_dict"
        )
        ckpt_dict = ckpt

    # to update the model using the pretrained models
    for key_iter, k in enumerate(ckpt_dict.keys()):
        model_dict.update({k: ckpt_dict[k]})

    ssunet2.load_state_dict(model_dict)

    return ssunet1, signal_dilation, ssunet2


def cal_ssp_depth(ssunet1, signal_dilation, ssunet2, spad, tr, tp, lr, lc,device='cuda:0'):
    Tp = tp

    h, w = lr, lc
    spad = spad.todense()

    with torch.no_grad():
        M_mea = spad
        
        M_mea = np.asarray(M_mea).astype(np.float32).reshape([1, 1, w, h, -1])
        # cc = M_mea
        M_mea = np.transpose(M_mea, (0, 4, 3, 2, 1))
        # M_mea = torch.from_numpy(M_mea).cuda()
        M_mea = torch.from_numpy(M_mea).to(device)

        start_time = time.time()

        # Denoising
        out1 = ssunet1(M_mea)
        dilated_out = signal_dilation(out1)

        # Take the intersection of the raw data and the dilated_out
        dilated_out = dilated_out.permute(0, 2, 3, 4, 1)
        mask = dilated_out > 0
        M_mea = M_mea + 1
        dilated_out = M_mea * mask
        dilated_out = spconv.SparseConvTensor.from_dense(dilated_out)

        # Depth estimating
        out = ssunet2(dilated_out)
        mask = out == 0
        out[mask] = -20
        his = torch.squeeze(out)
        _, out = torch.max(his, dim=0)

        end_time = time.time()
        t_all = end_time - start_time

        # print(f"{t_all:.2f} seconds to process.")

        depth = out.data.cpu().numpy() * Tp * C / 2

        torch.cuda.empty_cache()

    return depth


def get_ssp_depth(spad, tr, tp, lr, lc,device='cuda:0'):
    ssunet1, signal_dilation, ssunet2 = init_model(device)

    depth = cal_ssp_depth(ssunet1, signal_dilation, ssunet2, spad, tr, tp, lr, lc)

    return depth

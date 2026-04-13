import os
import sys
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.append('../util')
from base_model_util import * 
from loss_util import ChamferLoss, calc_dcd, calc_fcd 


'''
example modules
'''


class TopNet(nn.Module):
    def __init__(self):
        super(TopNet, self).__init__()
        self.pcn_encoder = PcnEncoder()
        self.topnet_decoder = TopNetDecoder(1024, [2, 2, 2, 2, 2, 4, 4, 4])
        # 16384
        #self.topnet_decoder = TopNetDecoder(1024, [2, 2, 4, 4, 4, 4, 4, 4])
        self.loss = ChamferLossSegData() 
    
    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.pcn_encoder(x)
        x = self.topnet_decoder(x)
        x = x.permute(0, 2, 1)
        return x


class ChamferLossSegData(ChamferLoss):
    def __init__(self):
        super(ChamferLossSegData, self).__init__()

    def batch_forward(self, points, gts):
        return super(ChamferLossSegData, self).batch_forward(points, gts[1])


class ChamferLossSegData_test(ChamferLoss):
    def __init__(self, cd_type='cd', a=1e-4):
        super(ChamferLossSegData_test, self).__init__()
        self.cd_type = cd_type
        self.a = a
        if self.cd_type != 'cd':
            self.loss_name = [cd_type]
            self.loss_num = 1

    def batch_forward(self, points, gts):
        if self.cd_type == 'cd':
            res =  super(ChamferLossSegData, self).batch_forward(points, gts[1])
        elif self.cd_type == 'f1':
            res = calc_fcd(points, gts[1], self.a)
        elif self.cd_type == 'dcd':
            res = calc_dcd(points, gts[1])
        return [res]

if __name__ == '__main__':
    model = TopNet()
    x = torch.randn([4, 2048, 3])
    res = model(x)
    print(res.shape)
    



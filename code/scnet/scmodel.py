import os
import sys

cuda_index = '1'
os.environ["CUDA_VISIBLE_DEVICES"] = cuda_index

import torch
import torch.nn as nn
import torch.nn.functional as F


sys.path.append('../util')
from loss_util import *
from point_util import *
from base_model_util import *
import pointnet2_model_api_2 as PN2

from time_checker import TimeChecker

class SegEncoder(nn.Module):
    def __init__(self, input_channel_num=3, append_num=0):
        super(SegEncoder, self).__init__()
        self.pn2 = PN2.pointnet2_seg()
        '''
        self.K = 8
        self.input_channel_num = input_channel_num
        self.append_num = append_num
        self.conv_1 = PN2.PointConv(input_channel_num, [128, 128], self.K)
        self.conv_2 = PN2.PointConv(128, [256, 256], self.K)
        self.conv_3 = PN2.PointConv(256, [512, 256, 128], int(self.K/2), 256)
        self.conv_4 = PN2.PointConv(128, [256, 256], self.K, append_num)
        self.conv_5 = PN2.PointConv(256, [512, 256, 128], int(self.K/2), 256)
        self.conv_6 = PN2.PointConv(128, [256, 256], self.K)
        self.conv_7 = PN2.PointConv(256, [512, 256, 128], int(self.K/2), 256)
        self.conv_8 = PN2.PointConv(128, [256, 256], self.K)
        self.relu = nn.ReLU()
        '''

    def forward(self, xyz, append_feature=None, idx=None):
        '''
        xyz: [B, input_channel_num, N]
        feature: [B, append_num, N]
        '''
        B, _, N = xyz.shape
        l0_points, l0_global = self.pn2(xyz.permute(0, 2, 1))
        o1 = l0_points
        #o2 = torch.cat([l0_points, l0_points], 1)
        #gf1 = torch.max(o2, 2).values
        #gf1 = gf1.unsqueeze(2).repeat(1, 1, N)
        '''
        if idx is None:
            idx = PN2.get_k_neighbor(xyz.permute(0, 2, 1), self.K)

        
        
        x = xyz

        o1 = self.relu(self.conv_1(x, idx))                        # 128
        o2 = self.relu(self.conv_2(o1, idx))                         # 256

        gf1 = torch.max(o2, 2).values           
        gf1 = gf1.unsqueeze(2).repeat(1, 1, N)                  # 256

        o3 = self.relu(self.conv_3(o2, idx, gf1))    # 128
        o4 = self.relu(self.conv_4(o3, idx, append_feature))                         # 128

        gf2 = torch.max(o4, 2).values           
        gf2 = gf2.unsqueeze(2).repeat(1, 1, N)                  # 128        

        o5 = self.relu(self.conv_5(o4, idx, gf2))    # 128
        o6 = self.relu(self.conv_6(o5, idx))                         # 128

        gf3 = torch.max(o6, 2).values           
        gf3 = gf3.unsqueeze(2).repeat(1, 1, N)                  # 128        

        o7 = self.relu(self.conv_7(o6, idx, gf3))    # 128
        o8 = self.relu(self.conv_8(o7, idx))                         # 128
        
        gf4 = torch.max(o8, 2).values           
        gf4 = gf4.unsqueeze(2).repeat(1, 1, N)                  # 128        
        '''
        return o1
       
 

class SegDecoder(nn.Module):
    def __init__(self, input_channel_num=3, append_num=0):
        super(SegDecoder, self).__init__()
        self.input_channel_num = input_channel_num
        self.append_num = append_num 
        if self.append_num > 0:
            self.af_mlps = MlpConv(self.append_num, [512, 128, 128])
            self.mlps_4 = MlpConv(128+128+self.input_channel_num, [256, 128, 1])
        else:
            self.mlps_4 = MlpConv(128+self.input_channel_num, [256, 128, 1])

    def forward(self, xyz, features, append_feature=None):
        '''
        xyz: [B, input_channel_num, N]
        '''
        B, _, N = xyz.shape
        #[[o1, o2, gf1], [o3, o4, gf2], [o5, o6, gf3], [o7, o8, gf4]] = features
        o1 = features
        o8 = None
        if append_feature is not None:
            af_128 = self.af_mlps(append_feature)
            af_128 = af_128.repeat(1, 1, N)
            o44 = self.mlps_4(torch.cat([xyz, o1, af_128], 1))
        else:
            o44 = self.mlps_4(torch.cat([xyz, o1], 1))
        seg_res = torch.sigmoid(o44)
        seg_res = seg_res.permute(0, 2, 1)
 
        return seg_res, o8


class ComDecoder(nn.Module):
    def __init__(self, input_channel_num):
        super(ComDecoder, self).__init__()
        self.K = 16
        self.mlps1 = MlpConv(input_channel_num, [128, 256], nn.ReLU())
        self.mlps2 = MlpConv(512+3, [512, 512], nn.ReLU())
        self.mlps2_1 = MlpConv(512, [3])
        self.mlps3 = MlpConv(1024+3+self.K*3, [512, 256, 128, 3])

    def forward(self, xyz, feature=None):
        '''
        xyz: [B, 3, N]
        feature: [B, input_channel_num-3, N]
        '''
        B, _, N = xyz.shape
        if feature is not None:
            x = torch.cat([xyz, feature], 1)
        else:
            x = xyz
        o1 = self.mlps1(x)

        gf1 = torch.max(o1, 2).values
        gf1 = gf1.unsqueeze(2).repeat(1, 1, N)

        o2 = self.mlps2(torch.cat([xyz, o1, gf1], 1))
        
        gf2 = torch.max(o2, 2).values
        gf2 = gf2.unsqueeze(2).repeat(1, 1, N)
        
        o2_1 = self.mlps2_1(o2)

        xyz_pre = xyz + o2_1

        idx = PN2.get_k_neighbor(xyz_pre.permute(0, 2, 1), self.K)

        around_xyz = PN2.group(xyz_pre.contiguous(), idx.contiguous())
        around_xyz = around_xyz.permute(0, 2, 3, 1).reshape(B, N, -1).permute(0, 2, 1)
        
        o3 = self.mlps3(torch.cat([xyz, around_xyz, o2, gf2], 1))
        xyz += o3

        return xyz

class SCRM(nn.Module):
    def __init__(self, is_first=False):
        super(SCRM, self).__init__()
        self.is_first = is_first
        self.cgf_channel_num = 1024
        if is_first:
            self.seg_encoder = SegEncoder()
            self.seg_decoder = SegDecoder()
        else:
            #self.seg_net = SegNet(3+1, self.cgf_channel_num)
            self.seg_decoder = SegDecoder(3+1, self.cgf_channel_num)
        if is_first:
            self.com_net = PcnEncoder()
            self.com_mlps = TopNetDecoder(1024, [2, 2, 2, 2, 2, 4, 4, 4])
        else:
            self.com_net = PcnEncoder(3+1)
            self.com_mlps = ComDecoder(3+self.cgf_channel_num)
   
    def forward(self, partial, _CGF=None, _coarse=None, _SLF=None, _seg_res=None, idx=None, features=None):
        '''
        partial:    [B, N, 3]
        CGF:        [B, 1024, 1]
        coarse:     [B, N, 3]
        SLF:        [B, 128, N]
        seg_res:    [B, N, 1]
        '''
        B, N, _ = partial.shape
        partial = partial.permute(0, 2, 1)
        # seg
        if self.is_first:
            features = self.seg_encoder(partial)
            seg_res, SLF = self.seg_decoder(partial, features)
        else:
            seg_res, SLF = self.seg_decoder(torch.cat([partial, _seg_res.permute(0, 2, 1)], 1), features, _CGF)
        
        # com
        if self.is_first:
            CGF = self.com_net(partial)
            coarse = self.com_mlps(CGF).permute(0, 2, 1)
            CGF = CGF.unsqueeze(2)
        else:
            CGF = self.com_net(torch.cat([partial, _seg_res.permute(0, 2, 1)], 1))
            CGF = CGF.unsqueeze(2)
            coarse = torch.cat([partial.permute(0, 2, 1)*_seg_res, _coarse], 1)
            # fps
            coarse = PN2.FPS(coarse, N)
            # com mlps
            coarse = self.com_mlps(coarse.permute(0, 2, 1), CGF.repeat(1, 1, N)).permute(0, 2, 1)
        return CGF, coarse, SLF, seg_res, idx, features


class SCNet(nn.Module):
    def __init__(self, rm_num=4, run_num=4):
        '''
        if (run_num>rm_num), the last rm will forward (run_num-rm_num) times
        '''
        super(SCNet, self).__init__()
        self.rm_num = rm_num
        self.run_num = run_num
        self.rms = nn.ModuleList()
        self.rms.append(SCRM(True))
        for i in range(rm_num-1):
            self.rms.append(SCRM())
        self.loss = SCLoss(run_num)

    def forward(self, data):
        partial = data
        CGF = None
        coarse = None
        SLF = None
        seg_res = None
        idx = None
        features = None
        RES = []
        for i in range(self.run_num):
            rm_idx = min(i, self.rm_num-1)
            res = self.rms[rm_idx](partial, CGF, coarse, SLF, seg_res, idx, features)
            CGF, coarse, SLF, seg_res, idx, features = res
            RES.append([seg_res, coarse])
        return RES


class SCLoss(BasicLoss):
    def __init__(self, num):
        super(SCLoss, self).__init__()
        self.num = num
        self.loss_name = ['loss']
        for i in range(num):
            self.loss_name.append('seg%d'%i)
            self.loss_name.append('cd%d'%i)
        self.loss_num = len(self.loss_name)

        self.cd_loss = ChamferLoss()

    def batch_forward(self, x, gt):
        gt_seg, gt_points = gt
        res = [0]
        for i in range(self.num):
            res_seg, res_points = x[i]
            # seg 
            seg = seg_loss(res_seg, gt_seg)
            res[0] += seg * 1e-2
            res.append(seg)
            
            # com
            cd, _, _ = self.cd_loss.batch_forward(res_points, gt_points)
            res[0] += cd
            res.append(cd)

        return res
 
class SCLoss_test(BasicLoss):
    def __init__(self, num):
        super(SCLoss_test, self).__init__()
        self.num = num
        self.loss_name = ['loss']
        for i in range(num):
            self.loss_name.append('seg%d'%i)
            self.loss_name.append('cd%d'%i)
        self.loss_name.append('acc')
        self.loss_num = len(self.loss_name)

        self.cd_loss = ChamferLoss()

    def batch_forward(self, x, gt):
        gt_seg, gt_points = gt
        res = [0]
        for i in range(self.num):
            res_seg, res_points = x[i]
            # seg 
            seg = seg_loss(res_seg, gt_seg)
            res[0] += seg * 1e-2
            res.append(seg)
            
            # com
            cd, _, _ = self.cd_loss.batch_forward(res_points, gt_points)
            res[0] += cd
            res.append(cd)
        res.append(acc_for_seg(x[-1][0], gt_seg))
        return res
        
      
if __name__ == '__main__':
    tc = TimeChecker()
    B = 12
    N = 2048
    pc = torch.randn(B, N, 3).cuda()
    net = SCNet().cuda()

    optimizer = torch.optim.Adam(net.parameters(), lr=0.001, weight_decay=0)
    optimizer.zero_grad()
    tc.start('forward')
    out = net(pc)
    tc.end()
    gt_seg = torch.randn(B, N, 1).cuda()
    gt_points = torch.randn(B, N, 3).cuda()
    tc.start('loss')
    loss = net.loss(out, [gt_seg, gt_points]) 
    tc.end()
    tc.start('backward')
    loss[0].backward()
    tc.end()
    tc.start('opt')
    optimizer.step()
    tc.end()

    input()

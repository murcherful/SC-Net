import os
import sys

cuda_index = '3'
os.environ["CUDA_VISIBLE_DEVICES"] = cuda_index

import torch
from torch.utils.data import Dataset

sys.path.append('../util')
from test_util import TestFramework
from my_dataset import SegComDataset
from loss_util import ChamferLoss, ChamferLossSqrt
from io_util import *

import argparse
from scmodel import SCNet, SCLoss_test

net = SCNet(3, 3)
#net = SCNet(4, 4)
#net = SCNet(2, 2)

def save_func(path, inputs, gts, outputs, criterion, loss, time):
    if not os.path.exists(path):
        os.mkdir(path)
    inputs = inputs.to('cpu').detach().numpy()[0]
    gts_seg = gts[0].to('cpu').detach().numpy()[0]
    gts_point = gts[1].to('cpu').detach().numpy()[0]
    outputs_seg = outputs[-1][0].to('cpu').detach().numpy()[0]
    outputs_point = outputs[-1][1].to('cpu').detach().numpy()[0]
    write_point_cloud_with_seg_as_ply(os.path.join(path, 'gt_seg'), inputs, gts_seg) 
    write_point_cloud_with_seg_as_ply(os.path.join(path, 'res_seg'), inputs, outputs_seg)
    write_point_cloud_with_seg_f_as_ply(os.path.join(path, 'res_seg_f'), inputs, outputs_seg)
    write_point_cloud_as_ply(os.path.join(path, 'gt_point'), gts_point)
    write_point_cloud_as_ply(os.path.join(path, 'res_point'), outputs_point)
    text = ''
    for j, name in enumerate(criterion.loss_name):
        text += '%s: %f, ' % (name, loss[j])
    with open(os.path.join(path, 'loss.log'), 'w') as f:
        f.write(text + '\n')
        f.write('time: %f\n' % time)


def test(args):
    valid_dataset = SegComDataset(args.lmdb_valid, args.input_point_number, args.gt_point_number, args.data_type, args.is_seg)

    net.loss = SCLoss_test(net.loss.num)

    test_framework = TestFramework(args.log_dir, cuda_index)
    test_framework._set_dataset(args.lmdb_valid, valid_dataset)
    test_framework._set_net(net, 'SCNet')
    criterion = net.loss
    test_framework.test(save_func, last_epoch=120, save_index=[0,1,2,3])

if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    parser.add_argument('--lmdb_valid', default='/home/mcf/data/works/sc/data/sc_data/sc_data_alldata_test.lmdb')
    
    parser.add_argument('--is_seg', type=int, default=True)

    parser.add_argument('--log_dir', default='log_sc')
    parser.add_argument('--data_type', type=int, default=SegComDataset.STD)
    
    parser.add_argument('--input_point_number', type=int, default=2048)
    parser.add_argument('--gt_point_number', type=int, default=2048)
    parser.add_argument('--res_dir', default=None)

    args = parser.parse_args()
    test(args)



import os
import sys

cuda_index = '1'
os.environ["CUDA_VISIBLE_DEVICES"] = cuda_index

import torch
from torch.utils.data import Dataset

sys.path.append('../util')
# from test_util_outputmodel import TestFramework
# from my_dataset_outputloss import SegComDataset

from test_util import TestFramework
from my_dataset_pn2seg import SegComDataset
#from my_dataset import SegComDataset

from loss_util import ChamferLoss, ChamferLossSqrt
from io_util import *

import argparse
from model_topnet import TopNet, ChamferLossSegData_test

def test(args):
    valid_dataset = SegComDataset(args.lmdb_valid, args.input_point_number, args.gt_point_number, args.data_type, args.is_seg)

    net = TopNet()
    net.loss = ChamferLossSegData_test('dcd', 1e-3)
    total = sum(p.numel() for p in net.parameters())
   

    test_framework = TestFramework(args.log_dir, cuda_index)
    test_framework._set_dataset(args.lmdb_valid, valid_dataset)
    test_framework._set_net(net, 'TopNet')
    criterion = ChamferLossSqrt()
    def save_func(path, inputs, gts, outputs, criterion, loss, time):
        if not os.path.exists(path):
            os.mkdir(path)
        inputs = inputs.to('cpu').detach().numpy()[0]
        gts = gts[1].to('cpu').detach().numpy()[0]
        outputs = outputs.to('cpu').detach().numpy()[0]
        write_point_cloud(inputs, os.path.join(path, 'input')) 
        write_point_cloud(gts, os.path.join(path, 'gt'))
        write_point_cloud(outputs, os.path.join(path, 'res'))
        text = ''
        for j, name in enumerate(criterion.loss_name):
            text += '%s: %f, ' % (name, loss[j])
        with open(os.path.join(path, 'loss.log'), 'w') as f:
            f.write(text + '\n')
            f.write('time: %f\n' % time)

    #test_framework.test(save_func, save_index=[0,8])
    #test_framework.test(save_func, save_index=list(range(10)))
    
    save_id_list = ['scene0011_00-table-15_view_1', 'scene0505_00-table-9_view_0', 'scene0211_02-table-7_view_0', 'scene0341_01-table-7_view_0',
                    'scene0439_01-cabinet-7_view_1', 'scene0092_03-cabinet-11_view_1', 'scene0439_01-cabinet-7_view_0', 'scene0092_03-cabinet-11_view_0',
                    'scene0277_00-bed-3_view_0', 'scene0580_00-bed-1_view_0', 'scene0521_00-bed-1_view_0', 'scene0223_02-bed-3_view_0',
                    'scene0301_02-sofa-0_view_0', 'scene0301_02-sofa-0_view_1', 'scene0591_01-sofa-10_view_1', 'scene0647_01-sofa-6_view_1',
                    'scene0525_00-chair-10_view_0', 'scene0066_00-chair-13_view_1', 'scene0030_01-chair-10_view_0', 'scene0004_00-chair-3_view_0',
                    'scene0630_04-bookshelf-11_view_0', 'scene0190_00-bookshelf-2_view_1', 'scene0630_04-bookshelf-7_view_1', 'scene0525_00-bookshelf-4_view_0',
                    'scene0468_02-trash_bin-9_view_1', 'scene0468_02-trash_bin-9_view_0', 'scene0009_01-trash_bin-9_view_1', 'scene0511_00-trash_bin-0_view_1',
                    'scene0702_02-tub-2_view_0', 'scene0207_00-tub-14_view_1', 'scene0509_00-tub-2_view_1', 'scene0170_01-tub-1_view_1',
                    'scene0092_04-tv or monitor-12_view_0', 'scene0591_02-tv or monitor-6_view_1', 'scene0025_01-tv or monitor-11_view_0', 'scene0166_00-tv or monitor-7_view_1',
                    'scene0006_00-lamp-7_view_1', 'scene0654_00-lamp-8_view_1', 'scene0006_01-lamp-9_view_0', 'scene0160_03-lamp-8_view_1',]
    #test_framework.test_save_model(save_func, save_id_list, last_epoch=240)
    #test_framework.test(save_func, last_epoch=40)

    test_framework.test(save_func)
    print("Total params: %.2fM" % (total/1e6))

if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    #parser.add_argument('--lmdb_valid', default='/home/mcf/data/works/sc/data/sc_data/sc_data_chair_test.lmdb')
    #parser.add_argument('--lmdb_valid', default='/home/mcf/data/works/sc/data/sc_data/sc_data_table_test.lmdb')
    parser.add_argument('--lmdb_valid', default='/home/mcf/data/works/sc/data/sc_data/sc_data_alldata_test_ptseg.lmdb')
    #parser.add_argument('--lmdb_valid', default='/home/mcf/data/works/sc/data/sc_data/sc_data_alldata_test.lmdb')
    #parser.add_argument('--log_dir', default='log_chair/')
    parser.add_argument('--log_dir', default='log_std_all_ptseg/')
    parser.add_argument('--data_type', type=int, default=SegComDataset.STD)
    parser.add_argument('--is_seg', type=int, default=True)
    parser.add_argument('--input_point_number', type=int, default=2048)
    parser.add_argument('--gt_point_number', type=int, default=2048)
    parser.add_argument('--res_dir', default=None)

    args = parser.parse_args()
    test(args)



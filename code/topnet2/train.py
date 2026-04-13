import os
import sys

cuda_index = '1'
os.environ["CUDA_VISIBLE_DEVICES"] = cuda_index

import torch
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

sys.path.append('../util')
from train_util_2 import TrainFramework
from my_dataset_pn2seg import SegComDataset
from loss_util import ChamferLoss, ChamferLossSqrt

import argparse

from model_topnet import TopNet


def train(args):
    #device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_dataset = SegComDataset(args.lmdb_train, args.input_point_number, args.gt_point_number, args.data_type, args.is_seg)

    valid_dataset = SegComDataset(args.lmdb_valid, args.input_point_number, args.gt_point_number, args.data_type, args.is_seg)
    
    net = TopNet()

    optimizer = 'Adam'

    train_framework = TrainFramework(args.batch_size, args.log_dir, args.restore, cuda_index)
    train_framework._set_dataset(args.lmdb_train, args.lmdb_valid, train_dataset, valid_dataset)
    train_framework._set_net(net, 'TopNet')
    train_framework._set_optimzer(optimizer, lr=3e-5, weight_decay=0)
    #train_framework.train(2, save_pre_epoch=1, print_pre_step=10, test_pre_step=100)
    train_framework.train(args.max_epoch, save_pre_epoch=20)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    
    #parser.add_argument('--lmdb_train', default='/home/mcf/data/works/sc/data/sc_data/sc_data_chair_train.lmdb')
    #parser.add_argument('--lmdb_train', default='/home/mcf/data/works/sc/data/sc_data/sc_data_table_train.lmdb')
    parser.add_argument('--lmdb_train', default='/home/mcf/data/works/sc/data/sc_data/sc_data_alldata_train_ptseg.lmdb')
    #parser.add_argument('--lmdb_valid', default='/home/mcf/data/works/sc/data/sc_data/sc_data_chair_valid.lmdb')
    #parser.add_argument('--lmdb_valid', default='/home/mcf/data/works/sc/data/sc_data/sc_data_table_valid.lmdb')
    parser.add_argument('--lmdb_valid', default='/home/mcf/data/works/sc/data/sc_data/sc_data_alldata_test_pn2seg.lmdb')
    #parser.add_argument('--log_dir', default='log_chair/')
    #parser.add_argument('--log_dir', default='log_table/')
    parser.add_argument('--restore', action='store_true')

    #parser.add_argument('--log_dir', default='log_std_chair/')
    #parser.add_argument('--data_type', type=int, default=SegComDataset.STD)
    #parser.add_argument('--is_seg', type=int, default=False)

    parser.add_argument('--log_dir', default='log_std_all_ptseg/')
    parser.add_argument('--data_type', type=int, default=SegComDataset.STD)
    parser.add_argument('--is_seg', type=int, default=False)

    #parser.add_argument('--log_dir', default='log_std_all_noise/')
    #parser.add_argument('--data_type', type=int, default=SegComDataset.STD)
    #parser.add_argument('--is_seg', type=int, default=True)

    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--input_point_number', type=int, default=2048)
    parser.add_argument('--gt_point_number', type=int, default=2048)
    parser.add_argument('--max_epoch', type=int, default=120)
    
    args = parser.parse_args()
    train(args)

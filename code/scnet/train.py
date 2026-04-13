import os
import sys

cuda_index = '1'
os.environ["CUDA_VISIBLE_DEVICES"] = cuda_index

import torch
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

sys.path.append('../util')
from train_util_2 import TrainFramework
from my_dataset import SegComDataset
from loss_util import ChamferLoss, ChamferLossSqrt

import argparse

from scmodel import SCNet


class FUNC:
    def __init__(self, is_save_by_seg_loss=True):
        self.best_valid_loss = 1e7
        self.is_save_by_seg_loss = is_save_by_seg_loss

    def after_valid_func(self, tf, loss_recorder):
        if self.is_save_by_seg_loss:
            t_loss = loss_recorder['AVG'][-2]
        else:
            t_loss = loss_recorder['AVG'][-1]
            
        if t_loss <= self.best_valid_loss:
            self.best_valid_loss = t_loss
            if self.is_save_by_seg_loss:
                save_path = os.path.join(tf.log_dir, 'model-best-seg.pkl')
                torch.save(tf.net.state_dict(), save_path)
                tf.logger.log_file('Best save to: ' + save_path + (' with seg loss: %f' % t_loss))
            else:
                save_path = os.path.join(tf.log_dir, 'model-best-com.pkl')
                torch.save(tf.net.state_dict(), save_path)
                tf.logger.log_file('Best save to: ' + save_path + (' with com loss: %f' % t_loss))

    def restore_func(self, tf):
        last_model_path = 'log_chair_3/model-best-seg-2.pkl'
        tf.net.load_state_dict(torch.load(last_model_path))
        tf.logger.log_info('Restore last model: ' + last_model_path)
        for scrm in tf.net.rms:
            for parameter in scrm.seg_net.parameters():
                parameter.requires_grad = False
        tf.logger.log_info('Freeze seg net')
        tf.optimizer = torch.optim.Adam(tf.net.parameters(), lr=tf.lr, weight_decay=tf.weight_decay)
        return last_model_path


def train(args):
    func = FUNC(is_save_by_seg_loss=True)

    #device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_dataset = SegComDataset(args.lmdb_train, args.input_point_number, args.gt_point_number, args.data_type, args.is_seg)

    valid_dataset = SegComDataset(args.lmdb_valid, args.input_point_number, args.gt_point_number, args.data_type, args.is_seg)
    
    #net = SCNet()
    #net = SCNet(2, 2)
    net = SCNet(3, 3)
    #net = SCNet(4, 4)
    #net = SCNet(5, 5)

    optimizer = 'Adam'

    train_framework = TrainFramework(args.batch_size, args.log_dir, args.restore, cuda_index)
    train_framework._set_dataset(args.lmdb_train, args.lmdb_valid, train_dataset, valid_dataset)
    train_framework._set_net(net, 'SCNet10_pn2_2(3, 3), all data, b12, lr1e-4')
    train_framework._set_optimzer(optimizer, lr=1e-4, weight_decay=0)
    train_framework.train(args.max_epoch, print_pre_step=100, test_pre_step=1000, save_pre_epoch=10, after_valid_func=func.after_valid_func, restore_func=func.restore_func)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    
    parser.add_argument('--lmdb_train', default='/home/mcf/data/works/sc/data/sc_data/sc_data_alldata_train.lmdb')
    parser.add_argument('--lmdb_valid', default='/home/mcf/data/works/sc/data/sc_data/sc_data_alldata_valid.lmdb')

    parser.add_argument('--log_dir', default='log_sc/')
    parser.add_argument('--data_type', type=int, default=SegComDataset.STD)
    parser.add_argument('--is_seg', type=int, default=True)
    
    parser.add_argument('--restore', action='store_true')

    parser.add_argument('--batch_size', type=int, default=12)
    parser.add_argument('--input_point_number', type=int, default=2048)
    parser.add_argument('--gt_point_number', type=int, default=2048)
    parser.add_argument('--max_epoch', type=int, default=120)
    
    args = parser.parse_args()
    train(args)

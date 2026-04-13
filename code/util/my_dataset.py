import os
import sys

import torch
from torch.utils.data import Dataset, DataLoader

import lmdb

import msgpack
import msgpack_numpy   
msgpack_numpy.patch()

from print_util import *
from point_util import *
from io_util import *


class MyDataset(Dataset):
    def __init__(self, lmdb_path, input_point_num, gt_point_num, prefix='[MYDARASET]'):
        self.lmdb_path = lmdb_path
        self.input_point_num = input_point_num
        self.gt_point_num = gt_point_num
        self.prefix = prefix
        self.have_self_collate_fn = False
        # load lmdb
        self.env = lmdb.open(self.lmdb_path, subdir=False, readonly=True, map_size=1099511627776 * 2)
        self.db = self.env.begin()
        print_info('open db: ' + self.lmdb_path, prefix=self.prefix)
        # load keys
        self.keys = []
        keys = self.db.get(b'__keys__')
        if keys is not None:
            self.keys = msgpack.loads(keys, raw=False)
        else:
            for k in self.db.cursor(): 
                self.keys.append(k[0])
        self.size = len(self.keys)
        print_info('get %d entries' % self.size, prefix=self.prefix)


    def __del__(self):
        self.env.close()
        print_info('close db: ' + self.lmdb_path, prefix=self.prefix)


    def __len__(self):
        return self.size


    def __getitem__(self, index):
        buf = self.db.get(self.keys[index])
        data = msgpack.loads(buf, raw=False)
        _id, _image, _input, _gt, _camera_x, _camera_y = data
        _input = resample_pcd(_input, self.input_point_num)
        _input = _input.astype(np.float32)
        _gt = resample_pcd(_gt, self.gt_point_num)
        _gt = _gt.astype(np.float32)   # gt in lmdb data is string type 
        return _input, _gt, _id


    @staticmethod 
    def to_device(data, device):
        _ipcs = data[0].to(device)
        _cpcs = data[1].to(device)
        _ids = data[2]
        return _ipcs, _cpcs, _ids
    
    @staticmethod
    def _collate_fn(datas):
        _ipcs = torch.from_numpy(np.array([data[0] for data in datas]))
        _cpcs = torch.from_numpy(np.array([data[1] for data in datas]))
        _ids = [data[2] for data in datas]
        return _ipcs, _cpcs, _ids


class PcnDataset(MyDataset):
    def __init__(self, lmdb_path, input_point_num, gt_point_num, prefix='[PCNDATASET]'):
        MyDataset.__init__(self, lmdb_path, input_point_num, gt_point_num, prefix=prefix)
        self.obj_class_dict = {\
        '02691156':'plane',\
        '02828884':'bench',\
        '02933112':'cabinet',\
        '02958343':'car',\
        '03001627':'chair',\
        '03211117':'monitor',\
        '03636649':'lamp',\
        '03691459':'speaker',\
        '04090263':'firearm',\
        '04256520':'couch',\
        '04379243':'table',\
        '04401088':'cellphone',\
        '04530566':'watercraft',\
        }

    
    def __getitem__(self, index):
        buf = self.db.get(self.keys[index])
        data = msgpack.loads(buf, raw=False)
        _id, _input, _gt = data
        _input = resample_pcd(_input, self.input_point_num)
        _input = _input.astype(np.float32)
        _gt = resample_pcd(_gt, self.gt_point_num)
        _gt = _gt.astype(np.float32)   
        new_id = _id.split('_')[0]
        new_id = self.obj_class_dict[new_id]
        return _input, _gt, new_id


def point_multiply(M, pc):
    xyz1 = np.concatenate([pc, np.ones([pc.shape[0], 1])],1).transpose(1, 0)
    xyz1 = np.dot(M, xyz1)
    xyz1 = xyz1.transpose(1, 0)
    return xyz1[:,:3]


class SegComDataset(MyDataset):
    ORG = 1
    STD = 2
    STD_S = 3
    STD_R = 4
    STD_T = 5
    STD_RS = 6

    def __init__(self, lmdb_path, input_point_num, gt_point_num, type=1, is_seg=True, prefix='[SEGCOMDATASET]'):
        MyDataset.__init__(self, lmdb_path, input_point_num, gt_point_num, prefix=prefix)
        self.type = type
        self.is_seg = is_seg

    def remove_noise(self, points, seg):
        seg = seg > 0
        points = points[seg, :]
        seg = np.ones([points.shape[0]])
        return points, seg

    def trans(self, input_points, gt_points, TRS):
        if not self.type == self.ORG:
            M_T, M_R, M_S = TRS
            M = M_T.dot(M_R).dot(M_S)
            M = np.linalg.inv(M)
            if not self.type == self.STD:
                if self.type == self.STD_S:
                    M = M_S.dot(M)
                elif self.type == self.STD_R:
                    M = M_R.dot(M)
                elif self.type == self.STD_T:
                    M = M_T.dot(M)
                elif self.type == self.STD_RS:
                    M = M_R.dot(M_S).dot(M)
            input_points = point_multiply(M, input_points)
            gt_points = point_multiply(M, gt_points)
        return input_points, gt_points
    

    def __getitem__(self, index):
        buf = self.db.get(self.keys[index])
        data = msgpack.loads(buf, raw=False)
        _id, _input, _seg, _gt, _M_T, _M_R, _M_S = data
        #_input, _gt = self.to_center(_input, _gt)
        if not self.is_seg:
            _input, _seg = self.remove_noise(_input, _seg)
        _input, _gt = self.trans(_input, _gt, [_M_T, _M_R, _M_S])
        _input_all = np.concatenate([_input, np.expand_dims(_seg, 1)], 1)
        _input_all = resample_pcd(_input_all, self.input_point_num)
        _input = _input_all[:,:3].astype(np.float32)
        _seg = _input_all[:,3:].astype(np.float32)
        _gt = resample_pcd(_gt, self.gt_point_num)
        _gt = _gt.astype(np.float32)   
        _id = _id.split('-')[1]
        return _input, [_seg, _gt], _id

    @staticmethod
    def to_device(data, device):
        data = list(data)
        data[0] = data[0].to(device)
        data[1][0] = data[1][0].to(device)
        data[1][1] = data[1][1].to(device)
        return data

    @staticmethod
    def _collate_fn(datas):
        _ipcs = torch.from_numpy(np.array([data[0] for data in datas]))
        _segs = torch.from_numpy(np.array([data[1][0] for data in datas]))
        _cpcs = torch.from_numpy(np.array([data[1][1] for data in datas]))
        _ids = [data[2] for data in datas]
        return _ipcs, [_segs, _cpcs], _ids



# for test
LMDB_PATH = '/data/mcf/works/sc/data/sc_data/sc_data_chair_test.lmdb'

if __name__ == '__main__my_dataset':
    # test
    dataset = MyDataset(LMDB_PATH, 2048, 2048)
    loader = DataLoader(dataset, batch_size=4, shuffle=False)
    loader_ite = iter(loader)
    inputs, gts = loader_ite.next()
    print(inputs)
    print(gts.shape)


if __name__ == '__main__voxel_dataset':
    dataset = VoxelDataset(LMDB_PATH, 2048, 2048)
    loader = DataLoader(dataset, batch_size=4, shuffle=False)
    loader_ite = iter(loader)
    inputs, gts = loader_ite.next()
    print(inputs)

if __name__ == '__main__':
    BS = 8
    dataset = SegComDataset(LMDB_PATH, 2048, 2048, SegComDataset.ORG, False)
    loader = DataLoader(dataset, batch_size=BS, shuffle=False, collate_fn=dataset._collate_fn)
    loader_ite = iter(loader)
    inputs, gts, ids = loader_ite.next()
    inputs = inputs.to('cpu').detach().numpy()
    gts = gts[1].to('cpu').detach().numpy()
    for i in range(BS):
        write_point_cloud(inputs[i], '%d_input'%i)
        write_point_cloud(gts[i], '%d_gt'%i)

   

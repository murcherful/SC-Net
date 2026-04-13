# Collaborative Completion and Segmentation for Partial Point Clouds with Outliers

This repository contains PyTorch implementation for Collaborative Completion and Segmentation for Partial Point Clouds with Outliers (TVCG 2023).

## Install

We recommend using conda to create a virtual environment with `Python 3.7`, `CUDA 11.0`, `torch 1.8`.

```
pip install torch==1.8.0+cu111 torchvision==0.9.0+cu111 torchaudio==0.8.0 -f https://download.pytorch.org/whl/torch_stable.html
pip install tqdm termcolor msgpack msgpack-numpy open3d==0.9.0.0
conda install -c conda-forge python-lmdb
```

To build [PointNet2](https://github.com/erikwijmans/Pointnet2_PyTorch/tree/master/pointnet2_ops_lib) lib, you need to:

```
cd code/util/pointnet2_ops_lib
python setup.py install
```

## Dataset
Our training dataset can be downloaded here: [BaiduYun](https://pan.baidu.com/s/1ZzeIXoqVZ7gQpx_1CEdN1Q)(code: c4q9), [NJU Box](https://box.nju.edu.cn/d/aff586bc3d604871b45b/)(code: sc2023). Put the `lmdb` file into directory `data/sc_data`.


## Train
To train the network:
```
cd code/scnet
python train.py
```

## Test
We provide pre-trained weights: [BaiduYun](https://pan.baidu.com/s/1Ao2L4swmp_esjs6c4vAbSQ)(code: 197j), [NJU Box](https://box.nju.edu.cn/d/509bfde7a8f64c00b7ca/)(code: sc2023). Download the `pkl` file into directory `code/scnet/log_sc` and run following command:
```
cd code/scnet
python test.py
```

## License

MIT License

## Acknowledgements

[pointnet2 operation lib](https://github.com/erikwijmans/Pointnet2_PyTorch/tree/master/pointnet2_ops_lib)

[Scan2CAD](https://github.com/skanti/Scan2CAD)

[ScanNet](https://github.com/ScanNet/ScanNet)

[ShapeNet](https://shapenet.org/)

## Citation

```
@ARTICLE{Ma2023Coll,
  author={Ma, Changfeng and Yang, Yang and Guo, Jie and Wei, Mingqiang and Wang, Chongjun and Guo, Yanwen and Wang, Wenping},
  journal={IEEE Transactions on Visualization and Computer Graphics}, 
  title={Collaborative Completion and Segmentation for Partial Point Clouds With Outliers}, 
  year={2024},
  volume={30},
  number={9},
  pages={6118-6129},
  doi={10.1109/TVCG.2023.3328354}
}
```

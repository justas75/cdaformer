
import os
import glob
import torch.utils.data as data
import torch
import numbers
import imgvision as iv
import numpy as np
import scipy.io as sio
from torch import nn


#  Spatial Degradation
def getGaussiankernel(ksize,sigma):
    x = torch.arange( -(ksize-1)//2,(ksize-1)//2+1)
    kernel = torch.exp(-1/2*torch.pow(x/sigma,2))
    kernel/=kernel.sum()
    return kernel.view(-1,1).float()

class Spatial_Degradation(nn.Module):
    def __init__(self,sf,predefine=None,batch=1):
        super(Spatial_Degradation, self).__init__()

        if predefine is not False:
            kernel = torch.tensor(predefine).float()
            stride = sf
            sf = kernel.shape[0]
        else:
            kernel = getGaussiankernel(sf,sf//1.5)
            kernel @=kernel.T
            stride = sf
        if batch ==1 :

            self.down = nn.Conv2d(in_channels=1,out_channels=1,kernel_size=sf,stride=stride,bias=None)
            self.down.weight.data[0,0] = kernel
        self.down.requires_grad_(False)

    def forward(self,x):
        return self.down(x.transpose(1,0)).transpose(1,0)

class SpaDown(nn.Module):
    def __init__(self,sf,predefine=False):
        super(SpaDown, self).__init__()
        self.net = Spatial_Degradation(sf,predefine)
    def forward(self,x):
        return self.net(x)

def SpeDown(x,srf):
    return (x[0].permute(1,2,0) @srf) .permute(2,0,1).unsqueeze(0)

def generate_lrhsi(gt,net):
    return net(torch.tensor(gt.T).unsqueeze(0).float())

def generate_hrrgb(gt,srf):
    return gt @ srf

def get_pairs(gt,net,srf,noise=None,NSR_HSI=30,NSR_RGB=40):
    lrhsi = generate_lrhsi(gt,net)[0]
    hrrgb = torch.tensor(generate_hrrgb(gt,srf).T).float()


    if noise:
        lrhsi = iv.add_noise(lrhsi,NSR_HSI)
        hrrgb = iv.add_noise(hrrgb,NSR_RGB)
    return lrhsi,hrrgb

def getInputImgs(args,name,index,spadown,SRF,noise=False):
    dataset = Dataloader(name,args)
    GT = dataset.load(index)
    lr_hsi, hr_rgb = get_pairs(GT, spadown, SRF, noise=noise)
    return lr_hsi.unsqueeze(0),hr_rgb.unsqueeze(0),GT

class Dataloader():
    def __init__(self,name:str,opt):
        self.name = name
        self.opt = opt
        # Default CAVE dataset directory (MAT files with key 'data' and shape (C,H,W))
        self.cave_dir = '/root/workspace/dcn/degration/data/cavedataset'
        if self.name.upper() == 'CAVE':
            # Collect and sort all .mat files under the CAVE folder
            self.file_list = sorted(glob.glob(os.path.join(self.cave_dir, '*.mat')))
            # Keep a parallel list of base names for display/saving
            self.names = [os.path.splitext(os.path.basename(p))[0] for p in self.file_list]
        else:
            self.file_list = []
            self.names = []
    def load(self,index):
        if self.name.upper() =='CAVE':
            if not self.file_list:
                # Fallback: rebuild file list if not initialized
                self.file_list = sorted(glob.glob(os.path.join(self.cave_dir, '*.mat')))
                self.names = [os.path.splitext(os.path.basename(p))[0] for p in self.file_list]
            if index < 0 or index >= len(self.file_list):
                raise IndexError(f"CAVE index {index} out of range (0..{len(self.file_list)-1})")
            mat_path = self.file_list[index]
            base = sio.loadmat(mat_path)
            # CAVE MAT files use key 'data' with shape (C, H, W)
            if 'data' in base:
                Ground_Truth = base['data']
                if Ground_Truth.ndim == 3 and Ground_Truth.shape[0] < Ground_Truth.shape[-1]:
                    # Convert to (H, W, C)
                    Ground_Truth = Ground_Truth.transpose(1, 2, 0)
            else:
                # Fallback to legacy key names if present
                key = 'HSI' if 'HSI' in base else (list(base.keys())[-1])
                Ground_Truth = base[key]
                # Ensure (H, W, C)
                if Ground_Truth.ndim == 3 and Ground_Truth.shape[0] == 31:
                    Ground_Truth = Ground_Truth.transpose(1, 2, 0)

        elif self.name.upper()=='HARVARD':
            base = sio.loadmat('Multispectral Image Dataset/HARVARD/'+str(index)+'.mat')
            Ground_Truth = base['ref']
            Ground_Truth = Ground_Truth / Ground_Truth.max()
            Ground_Truth = Ground_Truth[:1024, :1024]

        return Ground_Truth

class RandomCrop(object):

    def __init__(self, size,  pad_if_needed=False, fill=0, factor=0,padding_mode='constant'):
        if isinstance(size, numbers.Number):
            self.size = (int(size), int(size))
        else:
            self.size = size

        self.pad_if_needed = pad_if_needed
        self.fill = fill
        self.padding_mode = padding_mode
        self.factor = factor

    @staticmethod
    def get_params(img, output_size,index_):
        h, w , _= img.shape
        th, tw = output_size
        h_ = h//th
        w_ = w //tw
        i = index_//w_
        j = index_%h_
        return i*th, j*tw,  th, tw


    def __call__(self, clean, noisy,lr,index_):

        h, w , _ = clean.shape
        sf = self.factor
        i,  j, h, w = self.get_params(clean, self.size,index_)
        # print(index_,i,j)
        return (clean[i : i + h,  j : j+w, :], noisy[i : i + h ,  j : j+w, :], lr[i//sf : i//sf + h//sf ,  j//sf : j//sf+w//sf, :])

    def __repr__(self):
        return self.__class__.__name__ + '(size={0}, padding={1})'.format(self.size, self.padding)

class Large_dataset(data.Dataset):

    def __init__(self, opt,patch_size,name='CAVE',type='train', crop=True):  # , root, fn, crop=True, loader=default_loader):
        SRF = np.load('./Dataloader_tool/srflib/NikonD700.npy')
        self.HR_list = []
        self.RGB_list = []
        self.LR_list = []
        Spatialdown = SpaDown(opt.sf, predefine=False)
        if name.upper() =='CAVE':
            self.n = 512 // patch_size
            # Build file list from the CAVE mat directory
            file_loader = Dataloader(name, opt)
            all_files = file_loader.file_list
            all_names = file_loader.names
            total = len(all_files)
            if total == 0:
                raise FileNotFoundError('No CAVE .mat files found in /root/workspace/dcn/degration/data/cavedataset')

            # Simple deterministic split: last 3 for eval, all for test, rest for train
            val_indices = list(range(max(0, total - 3), total))
            train_indices = list(range(0, max(0, total - 3)))
            test_indices = list(range(total))

            if type == 'train':
                data_set = train_indices
                self.test_name = [all_names[i] for i in train_indices]
            elif type == 'eval':
                data_set = val_indices
                self.test_name = [all_names[i] for i in val_indices]
            elif type == 'test':
                data_set = test_indices
                self.test_name = [all_names[i] for i in test_indices]
            else:
                data_set = test_indices
                self.test_name = [all_names[i] for i in test_indices]

        for i in data_set:
            HSI, MSI, GT = getInputImgs(opt,name, i, Spatialdown,SRF)

            self.HR_list.append(GT)
            self.RGB_list.append(MSI[0].permute([2,1,0]))
            self.LR_list.append(HSI[0].permute([2,1,0]))
        self.count = len(self.HR_list)
        self.channel = opt.msi_channel
        self.crop = crop
        self.factor = opt.sf
        if crop:
            self.crop_LR = RandomCrop(patch_size,factor=opt.sf)

        else:
            self.crop_LR = False

    def __getitem__(self, index_):

        index = index_ // (self.n**2)
        HR = self.HR_list[index]
        RGB = self.RGB_list[index]
        LR = self.LR_list[index]

        if self.crop:

            HR, RGB, LR = self.crop_LR(HR, RGB, LR,index_%(self.n**2))

        # -----------------------------------------------------

        LR = np.transpose(LR, [2, 0, 1])
        HR = np.transpose(HR, [2, 0, 1])
        RGB = np.transpose(RGB, [2, 0, 1])

        HR = torch.FloatTensor(HR)
        RGB = torch.FloatTensor(RGB)
        LR = torch.FloatTensor(LR)
        return (HR, LR, RGB)

    def __len__(self):
        return self.count*(self.n**2)


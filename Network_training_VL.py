from Networks import model_generator
from utils import save_checkpoint, PSNR_GPU, reshuffle
import time
import torch
from torch import nn
import numpy as np
import scipy.io as sio
import os

# Optional distributed imports
try:
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    from torch.utils.data.distributed import DistributedSampler
except Exception:  # pragma: no cover
    dist = None
    DDP = None
    DistributedSampler = None


def _dist_available():
    return dist is not None and dist.is_available() and dist.is_initialized()


def _is_main_process():
    return (not _dist_available()) or dist.get_rank() == 0
def train(model, training_data_loader, validate_data_loader, model_folder, optimizer, lr,
          start_epoch=0, end_epoch=2000, ckpt_step=50, RESUME=False, meta=False, train_sampler=None):
    PLoss = nn.L1Loss()
    lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer=optimizer, step_size=100,
                                                   gamma=0.5)
    if _is_main_process():
        print('Start training...')
    device = next(model.parameters()).device

    if not os.path.isdir(model_folder):
        os.makedirs(model_folder,exist_ok=True)
    if RESUME:
        path_checkpoint = model_folder + "{}.pth".format(start_epoch)
        checkpoint = torch.load(path_checkpoint, map_location=device)

        target = model.module if hasattr(model, 'module') else model
        target.load_state_dict(checkpoint['net'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        optimizer.param_groups[0]['lr'] = checkpoint["lr"] * 1.5
        start_epoch = checkpoint['epoch']
        if _is_main_process():
            print('Network is Successfully Loaded from %s' % (path_checkpoint))
    time_s = time.time()
    best=0
    best_epoch=0
    for epoch in range(start_epoch, end_epoch, 1):

        epoch += 1
        if train_sampler is not None and hasattr(train_sampler, 'set_epoch'):
            train_sampler.set_epoch(epoch)
        epoch_train_loss, epoch_val_loss = [], []
        psnr=[]
        psnr_train=[]
        # ============Epoch Train=============== #
        model.train()

        for iteration, batch in enumerate(training_data_loader, 1):
            GT, LRHSI, HRMSI = batch[0].to(device), batch[1].to(device), batch[2].to(device)
            optimizer.zero_grad()  # fixed
            output_HRHSI = model(LRHSI, HRMSI)
            Pixelwise_Loss = PLoss(output_HRHSI, GT)
            Myloss = Pixelwise_Loss
            epoch_train_loss.append(Myloss.item())  # save all losses into a vector for one epoch
            Myloss.backward()  # fixed
            optimizer.step()  # fixed
            psnr_train.append(PSNR_GPU(output_HRHSI, GT).item())
            if _is_main_process() and iteration % 25 == 0:
                print("===> Epoch[{}]({}/{}): Loss: {:.6f}".format(epoch, iteration, len(training_data_loader), Myloss.item()))

        lr_scheduler.step()  # update lr

        t_loss = np.nanmean(np.array(epoch_train_loss))  # compute the mean value of all losses, as one epoch loss
        psnr_ = np.nanmean(np.array(psnr_train))
        if _is_main_process():
            print('Epoch: {}/{} \t training loss: {:.7f}\tpsnr:{:.2f}'.format(end_epoch, epoch, t_loss, psnr_))

        # ============Epoch Validate=============== #
        if (epoch % ckpt_step == 0) and _is_main_process() and (validate_data_loader is not None):
            model.eval()
            with torch.no_grad():
                for iteration, batch in enumerate(validate_data_loader, 1):
                    GT, LRHSI, HRMSI = batch[0].to(device), batch[1].to(device), batch[2].to(device)
                    target = model.module if hasattr(model, 'module') else model
                    output_HRHSI = target(LRHSI, HRMSI)
                    Pixelwise_Loss = PLoss(output_HRHSI, GT)
                    MyVloss = Pixelwise_Loss
                    epoch_val_loss.append(MyVloss.item())
                    psnr.append(PSNR_GPU(output_HRHSI, GT).item())
            v_loss = np.nanmean(np.array(epoch_val_loss))
            psnr = np.nanmean(np.array(psnr))

            if psnr > best:
                best = psnr
                best_epoch = epoch
                save_checkpoint(model_folder, model, optimizer, lr, epoch)

            print("             learning rate:%f" % (optimizer.param_groups[0]['lr']))
            print('             validate loss: {:.7f}'.format(v_loss))
            print('             PSNR: {:.7f}'.format(psnr))

    return best_epoch


def meta_train(model, training_data_loader):
    # ============Epoch Train=============== #
    device = next(model.parameters()).device
    for iteration, batch in enumerate(training_data_loader, 1):
        GT, LRHSI, HRMSI = batch[0].to(device), batch[1].to(device), batch[2].to(device)
        filename = training_data_loader.dataset.test_name
        it = training_data_loader.dataset.testlst[iteration-1]
        try:
            nm = filename[it].split('\\')[-1]
        except:
            nm = it

        model(LRHSI, HRMSI,nm)



def evalu_model_specific(model,opt,model_folder,test_epoch,end_epoch,dataset_name):
    import imgvision as iv
    import os
    from einops import rearrange
    from utils import SpaDown,getInputImgs,SpeDown

    patch_size = 512
    save_folder =model_folder+ dataset_name +'/'
    if not os.path.isdir(save_folder):
        os.mkdir(save_folder)
    path_checkpoint = model_folder + "{}.pth".format(test_epoch)
    checkpoint = torch.load(path_checkpoint)


    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    R = torch.tensor(np.load(opt.srfpath)).float().to(device)
    if dataset_name.lower()=='cave':
        # Adapt to local CAVE dataset under degration/data/cavedataset
        import glob
        cave_dir = '/root/workspace/dcn/degration/data/cavedataset'
        mat_files = sorted(glob.glob(os.path.join(cave_dir, '*.mat')))
        # Use base names for readability and iterate all scenes
        lst = [os.path.splitext(os.path.basename(p))[0] for p in mat_files]
        size = 512
    elif dataset_name.lower() =='harvard':
        lst=[ 74, 62, 71, 70, 57, 66, 75, 2, 35, 34, 23, 59, 29, 65, 28, 8, 43, 63, 42, 19, 13, 33,
                             20,36, 9]
        size = 1024
 
    for ax, idx in enumerate(lst):
        
        mx=0
        model.load_state_dict(checkpoint['net'])
        model = model.cuda()
        Spatialdown = SpaDown(opt.sf, predefine=None)
        if dataset_name.lower() == 'cave':
            # Load from local CAVE directory; key is 'data' with shape (C,H,W)
            base_path = os.path.join(cave_dir, f"{idx}.mat")
            base = sio.loadmat(base_path)
            if 'data' not in base:
                raise KeyError(f"'data' not found in {base_path}")
            GT = base['data'].transpose(1, 2, 0)
        else:
            base = sio.loadmat(f'Multispectral Image Dataset/{dataset_name}/{idx}.mat')
            GT = base['HSI']
        LRHSI, HRMSI, GT_ = getInputImgs(GT, dataset_name, Spatialdown,np.load(opt.srfpath))
        GT = torch.FloatTensor(GT_).T.unsqueeze(0).to(device)
        LRHSI,HRMSI = LRHSI.to(device), HRMSI.to(device)
        optimizer = torch.optim.Adam(model.parameters(),lr = 3e-5)
        PixelLoss=nn.L1Loss()
        Spatialdown = Spatialdown.to(device)
        LR,HR,GTs=[],[],[]

        for i in range(size//patch_size):
            for j in range(size//patch_size):
                LR.append(LRHSI[:,:,i*patch_size//32:(i+1)*patch_size//32,j*patch_size//32:(j+1)*patch_size//32])
                HR.append(HRMSI[:, :, i * patch_size:(i + 1)  * patch_size ,j * patch_size:(j + 1)  * patch_size])
                GTs.append(GT[:, :, i * patch_size:(i + 1)  * patch_size, j * patch_size:(j + 1)  * patch_size])

        LR = torch.cat(LR,dim=0)
        HR = torch.cat(HR, dim=0)
        GTs= torch.cat(GTs, dim=0)

        for epoch in range(end_epoch):
            for b in range(2):
                LR_,HR_ = LR[b*2:(b+1)*2],HR[b*2:(b+1)*2]
                # print(LR_.shape,HR_.shape)
                optimizer.zero_grad()
                Pred = model(LR_,HR_)
                Predlr = Spatialdown(rearrange(Pred,'(s b) c h w -> s (b c) h w', s=1))
                Predlr = rearrange(Predlr,' s (b c) h w -> (s b) c h w ',c=LR.shape[1])
                Prehr = SpeDown(Pred,R)
                loss = PixelLoss(Predlr,LR_)+PixelLoss(Prehr,HR_)
                loss.backward()
                optimizer.step()
            if epoch%10==0:
                model.eval()
                with torch.no_grad():
                    Pred = model(LR,HR)
                pr = PSNR_GPU(GTs, Pred).detach().cpu().numpy()
                print('\r{} Epoch: {}\tLoss: {:.4f}\tPSNR: {:.3f}\t Best PSNR:{:.3f}'.format(idx,epoch,loss.detach().cpu().numpy(),pr,mx), end='')
                if pr>mx and epoch>40:
                    Re = reshuffle(Pred,patch_size)
                    # iv.spectra_metric(Re,GT_).Evaluation()
                    # plt.imshow(iv.spectra().space(Re))
                    # plt.show()
                    np.save(save_folder+str(idx), Re)
                    mx=pr
                    current_lr = optimizer.param_groups[0]['lr'] if optimizer.param_groups else 0.0
                    save_checkpoint(save_folder, model, optimizer, current_lr, idx)


def main(args):

    # Distributed init (torchrun sets env vars)
    use_cuda = torch.cuda.is_available()
    local_rank = getattr(args, 'local_rank', -1)
    if local_rank < 0:
        try:
            local_rank = int(os.environ.get('LOCAL_RANK', 0))
        except Exception:
            local_rank = 0

    if getattr(args, 'distributed', False):
        backend = 'nccl' if use_cuda else 'gloo'
        if dist is None:
            raise RuntimeError('torch.distributed is not available but --distributed was set')
        dist.init_process_group(backend=backend, init_method='env://')
        if use_cuda:
            torch.cuda.set_device(local_rank)

    device_str = f'cuda:{local_rank}' if use_cuda else 'cpu'
    model, opt = model_generator(args.method, device_str)
    if getattr(args, 'distributed', False) and DDP is not None:
        model = DDP(model, device_ids=[local_rank] if use_cuda else None,
                    output_device=local_rank if use_cuda else None,
                    find_unused_parameters=True)

    model_folder = args.method + '/' + args.dataset + '/'

    if args.general:

        from torch.utils.data import DataLoader
        from Dataloader_tool import Large_dataset
        Train_data = Large_dataset(opt, args.patch_size, args.dataset, type='train')
        Val_data = Large_dataset(opt, args.patch_size, args.dataset, type='eval')

        # DDP sampler
        train_sampler = None
        if getattr(args, 'distributed', False) and DistributedSampler is not None:
            train_sampler = DistributedSampler(Train_data, shuffle=True, drop_last=False)

        training_data_loader = DataLoader(dataset=Train_data,
                                      num_workers=getattr(args, 'workers', 0),
                                      batch_size=args.batch_size,
                                      shuffle=(train_sampler is None),
                                      sampler=train_sampler,
                                      pin_memory=True, drop_last=False)
        if _is_main_process():
            validate_data_loader = DataLoader(dataset=Val_data,
                                          num_workers=getattr(args, 'workers', 0),
                                          batch_size=args.batch_size, shuffle=False,
                                          pin_memory=True, drop_last=True)
        else:
            validate_data_loader = None
        if args.meta:
            Test_data = Large_dataset(opt, args.patch_size, args.dataset, type='test')

            test_data_loader = DataLoader(dataset=Test_data, num_workers=getattr(args, 'workers', 0), batch_size=args.batch_size, shuffle=True,
                                              pin_memory=True, drop_last=False)
            opt.fusion_model_path = f'./UTAL/{args.dataset}/{args.start_epoch}.pth'

            opt.save_path = f'./UTAL/{args.dataset}/meta'
            opt.dataset = args.dataset
            opt.h_size = [args.patch_size]*2
            if _is_main_process() and not os.path.isdir(opt.save_path):
                os.makedirs(opt.save_path, exist_ok=True)

            if _is_main_process():
                meta_train(model, test_data_loader)

        else:
            optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
            bestepoch = train(
                model=model,
                training_data_loader=training_data_loader,
                validate_data_loader=validate_data_loader,
                model_folder=model_folder,
                optimizer=optimizer,
                lr=args.lr,
                start_epoch=args.start_epoch,
                end_epoch=args.epochs,
                ckpt_step=args.ckpt_step,
                RESUME=args.resume,
                meta=False,
                train_sampler=train_sampler
            )
    if args.specific and _is_main_process():
        evalu_model_specific(
            model=model,
            opt=opt,
            model_folder=model_folder,
            test_epoch=bestepoch,
            end_epoch=args.start_epoch,
            dataset_name=args.dataset
        )
    if args.unsupervised and _is_main_process():
        from Dataloader_tool import Large_dataset
        from fusion_mode import Unsupervisedfusion_VL
        from torch.utils.data import DataLoader
        import cv2
        blind = False
        model_i, opt_i = model_generator(args.method, device_str)
        Test_data = Large_dataset(opt_i, args.patch_size, args.dataset, type='test')
        test_data_loader = DataLoader(dataset=Test_data, num_workers=getattr(args, 'workers', 0), batch_size=args.batch_size, shuffle=False,
                                      pin_memory=True, drop_last=False)
        model_folder = args.method + '/' + args.dataset + '/'

        if blind is True:
            mat_save_path = 'E:/Multispectral Image Dataset\QB/test/Test(HxWxC)_qb_data8.mat'
        else:
            srf = np.load('Dataloader_tool/srflib/NikonD700.npy')
            psf = cv2.getGaussianKernel(opt_i.sf // 2 * 2 + 1, sigma=opt_i.sf * 0.866)
            sp_matrix = psf @ psf.T
            model_i.equip(srf, sp_matrix)
        Unsupervisedfusion_VL(model_i, model_folder, dataset=test_data_loader )

    # finalize distributed
    if getattr(args, 'distributed', False) and _dist_available():
        dist.barrier()
        dist.destroy_process_group()


if __name__=='__main__':

    import argparse
    parser = argparse.ArgumentParser(description='HSI-MSI Fusion Training/Testing Entrypoint')
    parser.add_argument('--method',           type=str, default='UDALN')
    parser.add_argument('--dataset',          type=str, default='CAVE', choices=['CAVE','HARVARD'])
    parser.add_argument('--batch_size',       type=int, default=1)
    parser.add_argument('--epochs',           type=int, default=2000)
    parser.add_argument('--ckpt_step',        type=int, default=50)
    parser.add_argument('--lr',               type=float, default=1e-4)
    parser.add_argument('--patch_size',            type=int, default=256, help='crop size used by dataset')
    parser.add_argument('--resume',           action='store_true',default=False, help='resume general training from checkpoint')
    parser.add_argument('--start_epoch',      type=int, default=300, help='resume start epoch (the ckpt name prefix)')
    parser.add_argument('--general',          default=False,action='store_true', help='run general training')

    parser.add_argument('--meta',             default=False,action='store_true', help='run meta_train instead of normal train')
    parser.add_argument('--unsupervised', default=False,action='store_true',
                        help='if unsupervised method')
    parser.add_argument('--specific', default=False, action='store_true',
                        help='run per-image specific finetuning/eval')
    # DDP & DataLoader options
    parser.add_argument('--distributed', default=False, action='store_true', help='enable DistributedDataParallel')
    parser.add_argument('--local_rank', type=int, default=-1, help='local rank passed by torchrun')
    parser.add_argument('--workers', type=int, default=0, help='DataLoader workers per process')
    parser.add_argument('--prefetch_factor', type=int, default=2, help='DataLoader prefetch factor (workers>0)')
    cfig = parser.parse_args()

    main(cfig)

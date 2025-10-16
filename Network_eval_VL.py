import os

import imgvision as iv
import numpy as np
import torch
from torch import nn
from torch.utils.tensorboard import SummaryWriter

from Networks import model_generator
from utils import PSNR_GPU, reshuffle, save_checkpoint


def _prepare_image_for_logging(tensor: torch.Tensor, max_channels: int = 3) -> torch.Tensor:
    """
    Prepare a CHW tensor for TensorBoard visualization by selecting up to `max_channels`
    channels and clamping to [0, 1].
    """
    if tensor.ndim == 4:
        tensor = tensor[0]
    if tensor.size(0) >= max_channels:
        tensor_vis = tensor[:max_channels]
    else:
        repeat_count = max_channels - tensor.size(0)
        tensor_vis = torch.cat([tensor, tensor[-1:].repeat(repeat_count, 1, 1)], dim=0)
    return tensor_vis.clamp(0.0, 1.0)


def Eva(opt, model, validate_data_loader, model_folder, start_epoch=100, t=4, name="recon", log_dir=None):
    path_checkpoint = model_folder + "{}.pth".format(start_epoch)
    checkpoint = torch.load(path_checkpoint)

    model.load_state_dict(checkpoint["net"])

    print("Network is Successfully Loaded from %s" % (path_checkpoint))

    writer = SummaryWriter(log_dir=log_dir) if log_dir else None

    model.eval()
    with torch.no_grad():
        for iteration, batch in enumerate(validate_data_loader, 1):
            GT, LRHSI, HRMSI = batch[0], batch[1].cuda(), batch[2].cuda()
            filename = validate_data_loader.dataset.test_name
            # GPU显存不够请使用改代码： 将图像分为t^2块，sf为上采样参数
            # output_HRHSI = torch.empty_like(GT)

            # n_ = GT.shape[2]
            # for i in range(t):
            #    for j in range(t):
            #        n = n_//t
            #        output_HRHSI[:,:,i*n:(i+1)*n,j*n:(j+1)*n] = model(LRHSI[:,:,i*n//opt.sf:(i+1)*n//opt.sf,j*n//opt.sf:(j+1)*n//opt.sf],
            #                                                          HRMSI[:,:,i*n:(i+1)*n,j*n:(j+1)*n])

            output_tensor = model(LRHSI, HRMSI)[0].detach().cpu()
            output_HRHSI = output_tensor.permute(1, 2, 0).numpy()
            GT_tensor = GT[0].detach().cpu()
            GT_np = GT_tensor.permute(1, 2, 0).numpy()

            metrics = iv.spectra_metric(output_HRHSI, GT_np).Evaluation()
            if metrics is not None and isinstance(metrics, dict) and writer:
                for key, value in metrics.items():
                    if isinstance(value, (int, float, np.floating, np.integer)):
                        writer.add_scalar(f"metrics/{key}", float(value), iteration)

            if writer:
                writer.add_image("reconstruction/prediction", _prepare_image_for_logging(output_tensor), iteration)
                writer.add_image("reconstruction/ground_truth", _prepare_image_for_logging(GT_tensor), iteration)

            np.save(model_folder + str(filename[iteration - 1]), output_HRHSI)

    if writer:
        writer.flush()
        writer.close()




if __name__=='__main__':

    from torch.utils.data import DataLoader

    # Build Network
    Method = 'CaFormer'

    model, opt = model_generator(Method,'cuda')

    dataset_name = 'CAVE'
    model_folder = '/root/workspace/dcn/CaFormer/CAVE/'
    patch_size= 512

    # Scheme Setting
    bestepoch= 1700
    log_dir = os.path.join(model_folder, "tensorboard_logs")

    from Dataloader_tool import Large_dataset
    Val_data = Large_dataset(opt,  patch_size,type='test')

    validate_data_loader = DataLoader(dataset=Val_data, num_workers=0, batch_size=1, shuffle=False,
                                          pin_memory=True, drop_last=False)

    Eva(opt, model, validate_data_loader, model_folder, bestepoch, log_dir=log_dir)

import os
import glob
import numpy as np
import scipy.io
import torch
import torch.nn.functional as F
from torchvision.transforms.functional import gaussian_blur
from tqdm import tqdm
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from itertools import product

# 设置matplotlib支持中文
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']  # 使用黑体或者DejaVu Sans
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

def _compute_horizontal_position_ratio(base_x: float, sensor_w: int, downsample_factor: int) -> float:
    """根据像素绝对坐标计算水平位置归一化结果。

    返回值范围约为[-1, 1]，以传感器中心为0，仅依赖全局尺寸与坐标，
    从而确保所有场景共享同一套色散倾斜公式。
    """
    if sensor_w <= 0 or downsample_factor <= 0:
        return 0.0

    half_block = downsample_factor / 2.0
    usable_half_width = (sensor_w - downsample_factor) / 2.0
    if usable_half_width <= 0:
        return 0.0

    sample_center_x = base_x - half_block  # 将色散起点换算到块中心
    normalized = (sample_center_x - sensor_w / 2.0) / usable_half_width
    return float(np.clip(normalized, -1.0, 1.0))


def _generate_offset_pairs(sensor_h: int,
                           sensor_w: int,
                           downsample_factor: int,
                           h_lr: int,
                           w_lr: int,
                           steps: int = 4):
    """生成均匀分布的offset组合，使得最终色散起点仍位于传感器有效区域内。

    返回值为列表，每个元素形式为(row_idx, col_idx, offset_y, offset_x)。
    """

    def _max_offset(size: int, lr_dim: int) -> float:
        usable = (lr_dim - 0.5) * downsample_factor
        return max(0.0, (size - 1) - usable)

    max_offset_y = _max_offset(sensor_h, h_lr)
    max_offset_x = _max_offset(sensor_w, w_lr)

    offset_y_values = np.linspace(0.0, max_offset_y, steps, dtype=np.float32)
    offset_x_values = np.linspace(0.0, max_offset_x, steps, dtype=np.float32)

    combos = []
    for row_idx, offset_y in enumerate(offset_y_values):
        for col_idx, offset_x in enumerate(offset_x_values):
            combos.append((row_idx, col_idx, float(offset_y), float(offset_x)))
    return combos

def create_degraded_sensor_image(hr_hsi, config, offset_y=0.0, offset_x=0.0):
    """
    根据论文中描述的退化过程，生成带误差的仿真传感器数据和理想的LR-HSI。
    此版本为每个光谱通道使用独立的、由二次函数决定的PSF。

    Args:
        hr_hsi (np.ndarray): 高分辨率高光谱图像 (H, W, C)。
        config (dict): 包含所有退化参数的字典。

    Returns:
        tuple: (degraded_sensor_image, lr_hsi, coord_map)
               - degraded_sensor_image (np.ndarray): 模拟的2D传感器图像 (H_sensor, W_sensor)。
               - lr_hsi (np.ndarray): 与色散起点对应的低分辨率高光谱图像 (H_lr, W_lr, C)。
               - coord_map (np.ndarray): 色散起点绝对坐标映射 (H_lr, W_lr, 2)，顺序为(y, x)。
    """
    # --- 步骤 0: 基于色散起点采样得到对应的LR-HSI (Y) ---
    h, w, num_bands = hr_hsi.shape
    h_lr, w_lr = h // config['downsample_factor'], w // config['downsample_factor']

    downsample_factor = config['downsample_factor']
    sensor_h, sensor_w = h, w  # 传感器与HR尺寸一致

    y_centers = offset_y + (np.arange(h_lr) + 0.5) * downsample_factor
    x_centers = offset_x + (np.arange(w_lr) + 0.5) * downsample_factor

    y_centers = np.clip(y_centers, 0.0, sensor_h - 1.0001)
    x_centers = np.clip(x_centers, 0.0, sensor_w - 1.0001)

    coord_map = np.zeros((h_lr, w_lr, 2), dtype=np.float32)
    coord_map[:, :, 0] = y_centers[:, None]
    coord_map[:, :, 1] = x_centers[None, :]

    hr_hsi_tensor = torch.from_numpy(hr_hsi.astype(np.float32)).permute(2, 0, 1).unsqueeze(0)
    norm_y = coord_map[:, :, 0] / (sensor_h - 1) * 2 - 1
    norm_x = coord_map[:, :, 1] / (sensor_w - 1) * 2 - 1
    sampling_grid = torch.from_numpy(np.stack((norm_x, norm_y), axis=-1)).unsqueeze(0)
    sampled_lr = F.grid_sample(
        hr_hsi_tensor,
        sampling_grid,
        mode='bilinear',
        padding_mode='border',
        align_corners=True
    )
    lr_hsi = sampled_lr.squeeze(0).permute(1, 2, 0).numpy()

    # --- 步骤 1, 2, 3: 采样、偏移、并应用逐通道的PSF ---
    # 传感器图像固定为原始HR-HSI的空间尺寸
    # 初始化最终的传感器图像
    final_degraded_sensor_image = np.zeros((sensor_h, sensor_w), dtype=np.float32)

    # 修改映射逻辑：外层循环空间位置，内层循环波段
    # 这样每个色散条带包含不同波段的同一个空间位置
    for r in tqdm(range(h_lr), desc="Processing spatial rows", leave=False):
        for c_idx in range(w_lr):
            # 当前空间位置对应的色散起点绝对坐标
            base_y = float(coord_map[r, c_idx, 0])
            base_x = float(coord_map[r, c_idx, 1])
            
            # 为当前空间位置的所有波段创建一个临时画布
            position_canvas = np.zeros((sensor_h, sensor_w), dtype=np.float32)
            
            # 内层循环：处理当前空间位置的所有波段
            for k in range(num_bands):
                intensity = lr_hsi[r, c_idx, k]
                if intensity == 0:
                    continue
                
                # 为当前波段创建单独的画布
                band_canvas = np.zeros((sensor_h, sensor_w), dtype=np.float32)
                
                # 为每个波段创建唯一的空间偏移，形成色散效果
                # 色散方向向上 - 使用浮点数计算确保平滑过渡
                band_offset_y = (k * 32) / num_bands    # 纵向偏移（向上色散）
                band_offset_x = (k * 4) / num_bands     # 横向偏移很小
                
                ideal_y = base_y - band_offset_y  # 向上色散（减去偏移量）
                ideal_x = base_x + band_offset_x

                # 应用几何偏移（仅依赖像素绝对坐标的全局公式）
                horizontal_pos_ratio = _compute_horizontal_position_ratio(
                    base_x,
                    sensor_w,
                    config['downsample_factor']
                )
                wavelength_ratio = k / (num_bands - 1)
                shift_x = config['max_horizontal_shift'] * wavelength_ratio * horizontal_pos_ratio
                shift_y = config['global_vertical_shift']
                # 取消高斯随机噪声
                # shift_x += np.random.randn() * config['shift_noise_std']
                # shift_y += np.random.randn() * config['shift_noise_std']

                final_x = ideal_x + shift_x
                final_y = ideal_y + shift_y

                # 确保坐标在传感器范围内
                if final_x < 0 or final_x >= sensor_w - 1 or final_y < 0 or final_y >= sensor_h - 1:
                    continue

                # 双线性插值到波段专用画布
                x0, y0 = int(np.floor(final_x)), int(np.floor(final_y))
                x1, y1 = x0 + 1, y0 + 1

                wa = (x1 - final_x) * (y1 - final_y)
                wb = (final_x - x0) * (y1 - final_y)
                wc = (x1 - final_x) * (final_y - y0)
                wd = (final_x - x0) * (final_y - y0)

                if 0 <= y0 < sensor_h and 0 <= x0 < sensor_w: band_canvas[y0, x0] += intensity * wa
                if 0 <= y0 < sensor_h and 0 <= x1 < sensor_w: band_canvas[y0, x1] += intensity * wb
                if 0 <= y1 < sensor_h and 0 <= x0 < sensor_w: band_canvas[y1, x0] += intensity * wc
                if 0 <= y1 < sensor_h and 0 <= x1 < sensor_w: band_canvas[y1, x1] += intensity * wd
                
                # 为当前波段k计算其独立的PSF参数
                # 将波段索引归一化到[-1, 1]，使得中心波段为0，两端为-1和1
                norm_k = (k / (num_bands - 1) - 0.5) * 2.0
                
                # 使用二次函数计算sigma和kernel_size
                # 当norm_k=0 (中心波段), 值为最小值; 当norm_k= +/-1 (边缘波段), 值为最大值
                sigma_range = config['psf_sigma_max'] - config['psf_sigma_min']
                sigma_k = sigma_range * (norm_k ** 2) + config['psf_sigma_min']
                
                kernel_range = config['psf_kernel_max'] - config['psf_kernel_min']
                kernel_size_k = int(np.ceil(kernel_range * (norm_k ** 2) + config['psf_kernel_min']))
                
                # 确保核大小是奇数
                if kernel_size_k % 2 == 0:
                    kernel_size_k += 1
                
                # 对当前波段的画布应用其专属的高斯模糊
                if np.any(band_canvas):
                    band_tensor = torch.from_numpy(band_canvas).unsqueeze(0).unsqueeze(0)
                    blurred_band = gaussian_blur(band_tensor, 
                                               kernel_size=[kernel_size_k, kernel_size_k], 
                                               sigma=[sigma_k, sigma_k])
                    
                    # 将模糊后的波段图像叠加到位置画布上
                    position_canvas += blurred_band.squeeze(0).squeeze(0).numpy()
            
            # 将处理完的位置画布叠加到最终的传感器图像上
            final_degraded_sensor_image += position_canvas

    return final_degraded_sensor_image, lr_hsi, coord_map


def visualize_dispersed_result_with_points(hr_hsi,
                                           degraded_sensor,
                                           base_name,
                                           output_dir,
                                           coord_map=None,
                                           downsample_factor=32):
    """可视化色散后的最终结果，并标出色散起点。"""

    plt.style.use('default')

    vis_dir = os.path.join(output_dir, 'dispersed_results')
    os.makedirs(vis_dir, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(24, 8))
    fig.suptitle(f'{base_name} - 色散效果与起点可视化', fontsize=18, fontweight='bold')

    rgb_bands = [25, 15, 5]
    rgb_hr = np.stack([hr_hsi[:, :, b] for b in rgb_bands], axis=2)
    rgb_hr = (rgb_hr - rgb_hr.min()) / (rgb_hr.max() - rgb_hr.min() + 1e-8)

    axes[0].imshow(rgb_hr)
    axes[0].set_title(f'原始高光谱图像 (RGB伪彩色)\n{hr_hsi.shape[0]}×{hr_hsi.shape[1]}×{hr_hsi.shape[2]}', fontsize=12)
    axes[0].axis('off')

    im1 = axes[1].imshow(degraded_sensor, cmap='hot')
    axes[1].set_title(f'色散后传感器图像\n{degraded_sensor.shape[0]}×{degraded_sensor.shape[1]}', fontsize=12)
    axes[1].axis('off')
    plt.colorbar(im1, ax=axes[1], shrink=0.8, pad=0.02)

    im2 = axes[2].imshow(degraded_sensor, cmap='hot', alpha=0.7)
    axes[2].set_title('色散结果 + 起点标记', fontsize=12)

    h, w = degraded_sensor.shape

    if coord_map is not None:
        y_positions = coord_map[:, :, 0]
        x_positions = coord_map[:, :, 1]
        h_lr, w_lr = coord_map.shape[:2]
    else:
        h_lr = hr_hsi.shape[0] // downsample_factor
        w_lr = hr_hsi.shape[1] // downsample_factor
        y_centers = (np.arange(h_lr) + 0.5) * downsample_factor
        x_centers = (np.arange(w_lr) + 0.5) * downsample_factor
        y_centers = np.clip(y_centers, 0, h - 1)
        x_centers = np.clip(x_centers, 0, w - 1)
        y_positions = np.repeat(y_centers[:, None], w_lr, axis=1)
        x_positions = np.repeat(x_centers[None, :], h_lr, axis=0)

    for r in range(h_lr):
        for c_idx in range(w_lr):
            base_y = float(y_positions[r, c_idx])
            base_x = float(x_positions[r, c_idx])

            if (r + c_idx) % 4 == 0:
                color = 'cyan'
                marker_size = 2
                alpha = 0.8
            else:
                color = 'yellow'
                marker_size = 1
                alpha = 0.6

            axes[2].scatter(base_x, base_y, c=color, s=marker_size * 10, alpha=alpha, marker='s')

            if r % 4 == 0 and c_idx % 4 == 0:
                axes[2].text(base_x + 5,
                             base_y - 5,
                             f'({r},{c_idx})',
                             color='white',
                             fontsize=6,
                             fontweight='bold',
                             bbox=dict(boxstyle='round,pad=0.2', facecolor='black', alpha=0.7))

    axes[2].text(0.02,
                 0.98,
                 f'起点网格: {h_lr}×{w_lr}\n总起点数: {h_lr * w_lr}',
                 transform=axes[2].transAxes,
                 verticalalignment='top',
                 bbox=dict(boxstyle='round', facecolor='black', alpha=0.7),
                 color='white',
                 fontsize=10)

    axes[2].axis('off')
    plt.colorbar(im2, ax=axes[2], shrink=0.8, pad=0.02)

    plt.tight_layout()
    plt.savefig(os.path.join(vis_dir, f'{base_name}_dispersed_with_points.png'), dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✓ {base_name} 色散结果与起点标记已保存到: {vis_dir}")


def visualize_multiple_scenes(scene_names, config=None):
    """
    为多个场景生成色散结果可视化
    
    Args:
        scene_names (list): 要处理的场景名称列表
        config (dict, optional): 配置参数
    """
    if config is None:
        config = {
            'downsample_factor': 32,
            'streak_spacing_x': 20,
            'streak_spacing_y': 10,
            'max_horizontal_shift': 8.0,
            'global_vertical_shift': 0.0,
            'shift_noise_std': 0.2,
            'psf_sigma_min': 1.0,
            'psf_sigma_max': 2.5,
            'psf_kernel_min': 3,
            'psf_kernel_max': 7,
        }
    
    input_dir = '/root/workspace/dcn/degration/data/cavedataset'
    output_dir = '/root/workspace/dcn/degration/data/cave_degration_sence1'
    os.makedirs(output_dir, exist_ok=True)
    
    # 为多个场景创建汇总可视化
    num_scenes = len(scene_names)
    cols = 3  # 每行3个场景
    rows = (num_scenes + cols - 1) // cols  # 计算需要的行数
    
    fig, axes = plt.subplots(rows, cols, figsize=(20, 7*rows))
    if rows == 1:
        axes = axes.reshape(1, -1)
    fig.suptitle('多场景色散效果对比', fontsize=20, fontweight='bold')
    
    processed_count = 0
    
    for i, scene_name in enumerate(scene_names):
        if not scene_name.endswith('.mat'):
            scene_name += '.mat'
            
        mat_path = os.path.join(input_dir, scene_name)
        
        if not os.path.exists(mat_path):
            print(f"⚠️ 文件不存在，跳过: {scene_name}")
            continue
            
        try:
            print(f"正在处理: {scene_name}")
            
            # 加载数据
            data = scipy.io.loadmat(mat_path)
            if 'data' not in data:
                print(f"⚠️ 文件中未找到'data'键，跳过: {scene_name}")
                continue
            
            hr_hsi = data['data']
            hr_hsi = hr_hsi.transpose(1, 2, 0)  # (C,H,W) -> (H,W,C)
            
            if hr_hsi.shape[2] != 31:
                print(f"⚠️ 通道数不为31，跳过: {scene_name}")
                continue
            
            # 生成降质数据（默认offset为0）
            degraded_sensor, ideal_lr_hsi, coord_map = create_degraded_sensor_image(hr_hsi, config)
            
            # 生成单独的可视化
            base_name = os.path.splitext(scene_name)[0]
            visualize_dispersed_result_with_points(
                hr_hsi,
                degraded_sensor,
                base_name,
                output_dir,
                coord_map=coord_map,
                downsample_factor=config['downsample_factor']
            )
            
            # 添加到汇总图中
            row = processed_count // cols
            col = processed_count % cols
            
            im = axes[row, col].imshow(degraded_sensor, cmap='hot')
            axes[row, col].set_title(f'{base_name}\n色散传感器图像', fontsize=12, fontweight='bold')
            axes[row, col].axis('off')
            
            # 为每个子图添加颜色条
            cbar = plt.colorbar(im, ax=axes[row, col], shrink=0.8)
            cbar.ax.tick_params(labelsize=10)
            
            processed_count += 1
            
        except Exception as e:
            print(f"⚠️ 处理 {scene_name} 时出错: {e}")
    
    # 隐藏多余的子图
    for i in range(processed_count, rows * cols):
        row = i // cols
        col = i % cols
        axes[row, col].axis('off')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'multiple_scenes_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\n✅ 完成！处理了 {processed_count} 个场景")
    print(f"📁 单独结果保存在: {os.path.join(output_dir, 'dispersed_results')}")
    print(f"📁 汇总对比图: {os.path.join(output_dir, 'multiple_scenes_comparison.png')}")


def main():
    # --- 配置参数 ---
    config = {
        'downsample_factor': 32,
        'streak_spacing_x': 20,
        'streak_spacing_y': 10,
        'max_horizontal_shift': 8.0,
        'global_vertical_shift': 0.0,
        'shift_noise_std': 0.2,
        # --- PSF二次函数参数（1x1-3x3范围，保证奇数）---
        'psf_sigma_min': 0.2,         # 中心波段的sigma (最清晰)
        'psf_sigma_max': 0.6,         # 边缘波段的sigma (最模糊)
        'psf_kernel_min': 1,          # 中心波段的kernel size (1x1)
        'psf_kernel_max': 3,          # 边缘波段的kernel size (3x3)
    }

    # --- 文件路径设置 ---
    input_dir = '/root/workspace/dcn/degration/data/cavedataset'
    output_dir = '/root/workspace/dcn/degration/data/cave_degration_sence1'

    os.makedirs(input_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    print(f"请将您的.mat格式的GT数据放入 '{input_dir}' 文件夹中。")
    print("每个.mat文件应包含一个名为 'data' 的键，数据格式为(31, 512, 512)。")
    print("-" * 50)

    mat_files = glob.glob(os.path.join(input_dir, '*.mat'))

    if not mat_files:
        print("未在输入文件夹中找到.mat文件。脚本将退出。")
        return

    for mat_path in tqdm(mat_files, desc="Processing files"):
        try:
            data = scipy.io.loadmat(mat_path)
            # CAVE数据集中的键是'data'而不是'HR_HSI'
            if 'data' not in data:
                print(f"警告: 文件 '{os.path.basename(mat_path)}' 中未找到 'data' 键，已跳过。")
                continue
            
            hr_hsi = data['data']
            # CAVE数据集的维度是(C, H, W)，需要转换为(H, W, C)
            hr_hsi = hr_hsi.transpose(1, 2, 0)
            
            # 确保通道数是31
            if hr_hsi.shape[2] != 31:
                 print(f"警告: 文件 '{os.path.basename(mat_path)}' 的通道数不为31，已跳过。")
                 continue

            base_name = os.path.splitext(os.path.basename(mat_path))[0]
            h, w, _ = hr_hsi.shape
            h_lr, w_lr = h // config['downsample_factor'], w // config['downsample_factor']

            offset_pairs = _generate_offset_pairs(
                sensor_h=h,
                sensor_w=w,
                downsample_factor=config['downsample_factor'],
                h_lr=h_lr,
                w_lr=w_lr,
                steps=4
            )

            for row_idx, col_idx, offset_y, offset_x in offset_pairs:
                variant_name = f"{base_name}_r{row_idx}_c{col_idx}"
                degraded_sensor, ideal_lr_hsi, coord_map = create_degraded_sensor_image(
                    hr_hsi,
                    config,
                    offset_y=offset_y,
                    offset_x=offset_x
                )

                output_path = os.path.join(output_dir, f"{variant_name}_degraded.mat")

                scipy.io.savemat(
                    output_path,
                    {
                        'sensor_image': degraded_sensor,
                        'lr_hsi': ideal_lr_hsi,
                        'coord_map': coord_map,
                        'offset_y': offset_y,
                        'offset_x': offset_x,
                        'downsample_factor': config['downsample_factor']
                    }
                )

                print(f"正在生成 {variant_name} 的色散结果可视化...")
                visualize_dispersed_result_with_points(
                    hr_hsi,
                    degraded_sensor,
                    variant_name,
                    output_dir,
                    coord_map=coord_map,
                    downsample_factor=config['downsample_factor']
                )
            
        except Exception as e:
            print(f"处理文件 '{os.path.basename(mat_path)}' 时发生错误: {e}")

    print("-" * 50)
    print(f"处理完成！所有仿真数据已保存至 '{output_dir}' 文件夹中。")
    print(f"可视化结果已保存至 '{os.path.join(output_dir, 'visualizations')}' 文件夹中。")


def visualize_single_file(mat_filename, config=None):
    """
    为单个MATLAB文件生成详细的可视化
    
    Args:
        mat_filename (str): MATLAB文件名（不含路径）
        config (dict, optional): 配置参数，如果为None则使用默认配置
    """
    if config is None:
        config = {
            'downsample_factor': 32,
            'streak_spacing_x': 20,
            'streak_spacing_y': 10,
            'max_horizontal_shift': 8.0,
            'global_vertical_shift': 0.0,
            'shift_noise_std': 0.2,
            'psf_sigma_min': 1.0,
            'psf_sigma_max': 2.5,
            'psf_kernel_min': 3,
            'psf_kernel_max': 7,
        }
    
    input_dir = '/root/workspace/dcn/degration/data/cavedataset'
    output_dir = './single_visualization/'
    os.makedirs(output_dir, exist_ok=True)
    
    mat_path = os.path.join(input_dir, mat_filename)
    
    if not os.path.exists(mat_path):
        print(f"错误：文件 {mat_path} 不存在!")
        return
    
    try:
        print(f"正在处理文件: {mat_filename}")

        # 加载数据
        data = scipy.io.loadmat(mat_path)
        if 'data' not in data:
            print(f"错误: 文件中未找到 'data' 键")
            return

        hr_hsi = data['data']
        hr_hsi = hr_hsi.transpose(1, 2, 0)  # (C,H,W) -> (H,W,C)

        if hr_hsi.shape[2] != 31:
            print(f"警告: 通道数不为31 (实际为{hr_hsi.shape[2]})")
            return

        # 生成降质数据
        print("正在生成降质数据...")
        degraded_sensor, ideal_lr_hsi, coord_map = create_degraded_sensor_image(hr_hsi, config)

        # 生成可视化
        base_name = os.path.splitext(mat_filename)[0]
        print("正在生成色散结果可视化...")
        visualize_dispersed_result_with_points(
            hr_hsi,
            degraded_sensor,
            base_name,
            output_dir,
            coord_map=coord_map,
            downsample_factor=config['downsample_factor']
        )

        # 保存处理后的数据为mat格式
        output_path = os.path.join(output_dir, f"{base_name}_degraded.mat")
        scipy.io.savemat(
            output_path,
            {
                'sensor_image': degraded_sensor,
                'lr_hsi': ideal_lr_hsi,
                'coord_map': coord_map,
                'downsample_factor': config['downsample_factor'],
                'original_hsi': hr_hsi
            }
        )

        print(f"✓ 完成！结果保存在: {output_dir}")
        print(f"  - 可视化图片: {os.path.join(output_dir, 'visualizations')}")
        print(f"  - 数据文件: {output_path}")

    except Exception as e:
        print(f"处理文件时发生错误: {e}")


if __name__ == '__main__':
    import sys
    
    if len(sys.argv) > 1:
        if sys.argv[1] == 'multi':
            # 多场景可视化模式
            print("多场景色散效果可视化模式")
            # 选择8个有代表性的场景
            selected_scenes = [
                'watercolors',      # 水彩画
                'flowers',          # 花朵  
                'feathers',         # 羽毛
                'balloons',         # 气球
                'face',             # 人脸
                'cloth',            # 布料
                'fake_and_real_peppers',  # 真假辣椒
                'oil_painting'      # 油画
            ]
            visualize_multiple_scenes(selected_scenes)
        else:
            # 如果提供了命令行参数，则可视化指定文件
            filename = sys.argv[1]
            if not filename.endswith('.mat'):
                filename += '.mat'
            print(f"单文件可视化模式: {filename}")
            visualize_single_file(filename)
    else:
        # 否则执行批量处理
        print("批量处理模式")
        main()
from plyfile import PlyData, PlyElement
import numpy as np
import argparse, os
from io import BytesIO


def run_ply2splat(input_file, output):
    print(f"Processing {input_file}...")
    point_cloud_data = process_ply_to_point_cloud(input_file)
    output_file = output
    save_ply_file(point_cloud_data, output_file)
    print(f"Saved {output_file}")


def process_ply_to_point_cloud(ply_file_path):
    plydata = PlyData.read(ply_file_path)
    vert = plydata["vertex"]

    # 提取 position 和 color 数据
    positions = np.stack([vert["x"], vert["y"], vert["z"]], axis=1).astype(np.float32)

    # 计算颜色（使用 SH_C0 参数）
    SH_C0 = 0.28209479177387814
    colors = np.stack([
        0.5 + SH_C0 * vert["f_dc_0"],
        0.5 + SH_C0 * vert["f_dc_1"],
        0.5 + SH_C0 * vert["f_dc_2"]
    ], axis=1)

    # 将颜色值限制在 [0, 1] 范围内，并转换为 uint8
    colors = (colors.clip(0, 1) * 255).astype(np.uint8)

    return positions, colors


def save_ply_file(point_cloud_data, output_path):
    positions, colors = point_cloud_data

    # 创建顶点数组
    vertex = np.zeros(len(positions), dtype=[
        ('x', 'f4'),
        ('y', 'f4'),
        ('z', 'f4'),
        ('red', 'u1'),
        ('green', 'u1'),
        ('blue', 'u1')
    ])

    # 填充数据
    vertex['x'] = positions[:, 0]
    vertex['y'] = positions[:, 1]
    vertex['z'] = positions[:, 2]
    vertex['red'] = colors[:, 0]
    vertex['green'] = colors[:, 1]
    vertex['blue'] = colors[:, 2]

    # 创建 PlyElement
    vertex_element = PlyElement.describe(vertex, 'vertex')

    # 保存为 PLY 文件
    PlyData([vertex_element], text=False).write(output_path)


if __name__ == "__main__":
    # 添加命令行参数解析
    parser = argparse.ArgumentParser(description="Convert Gaussian Splatting PLY to point cloud PLY")
    parser.add_argument("--input", "-i", required=True, help="Input PLY file path")
    parser.add_argument("--output", "-o", required=True, help="Output PLY file path")

    args = parser.parse_args()

    # 运行转换
    run_ply2splat(args.input, args.output)
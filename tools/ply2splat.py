from plyfile import PlyData
import numpy as np
import argparse, os
from io import BytesIO


def run_ply2splat(input_file, output):
    print(f"Processing {input_file}...")
    splat_data = process_ply_to_splat(input_file)
    output_file = output
    save_splat_file(splat_data, output_file)
    print(f"Saved {output_file}")


def process_ply_to_splat(ply_file_path):
    plydata = PlyData.read(ply_file_path)
    vert = plydata["vertex"]
    sorted_indices = np.argsort(
        -np.exp(vert["scale_0"] + vert["scale_1"] + vert["scale_2"])
        / (1 + np.exp(-vert["opacity"]))
    )
    buffer = BytesIO()
    for idx in sorted_indices:
        v = plydata["vertex"][idx]
        position = np.array([v["x"], v["y"], v["z"]], dtype=np.float32)
        scales = np.exp(
            np.array(
                [v["scale_0"], v["scale_1"], v["scale_2"]],
                dtype=np.float32,
            )
        )
        rot = np.array(
            [v["rot_0"], v["rot_1"], v["rot_2"], v["rot_3"]],
            dtype=np.float32,
        )
        SH_C0 = 0.28209479177387814
        color = np.array(
            [
                0.5 + SH_C0 * v["f_dc_0"],
                0.5 + SH_C0 * v["f_dc_1"],
                0.5 + SH_C0 * v["f_dc_2"],
                1 / (1 + np.exp(-v["opacity"])),
            ]
        )
        buffer.write(position.tobytes())
        buffer.write(scales.tobytes())
        buffer.write((color * 255).clip(0, 255).astype(np.uint8).tobytes())
        buffer.write(
            ((rot / np.linalg.norm(rot)) * 128 + 128)
            .clip(0, 255)
            .astype(np.uint8)
            .tobytes()
        )

    return buffer.getvalue()


def save_splat_file(splat_data, output_path):
    with open(output_path, "wb") as f:
        f.write(splat_data)


if __name__ == "__main__":
    # 添加命令行参数解析
    parser = argparse.ArgumentParser(description="Convert PLY file to splat format")

    # 必需参数：输入文件
    parser.add_argument("-i", "--input", help="Input PLY file path")

    # 可选参数：输出文件
    parser.add_argument("-o", "--output", help="Output splat file path (optional)")

    # 可选参数：是否应用坐标变换
    parser.add_argument("-t", "--transform", action="store_true",
                        help="Apply coordinate transformation (x-axis rotate -90 degrees)")

    # 解析参数
    args = parser.parse_args()

    # 检查输入文件是否存在
    if not os.path.exists(args.input):
        print(f"Error: Input file '{args.input}' does not exist")
        exit(1)

    # 如果没有指定输出文件，使用输入文件名替换扩展名
    if args.output is None:
        output_path = os.path.splitext(args.input)[0] + ".splat"
    else:
        output_path = args.output

    # 检查是否应用坐标变换
    if args.transform:
        print("Warning: Coordinate transformation option detected")
        print("Note: To actually apply transformation, you need to uncomment the transform line")
        print("      and comment the non-transform line in process_ply_to_splat() function")

    # 执行转换
    run_ply2splat(args.input, output_path)
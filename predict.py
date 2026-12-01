
import time
from pathlib import Path

import numpy as np
import torch
from unet3 import FaultUNet


ROOT = Path(__file__).resolve().parent

DATA_PATH = ROOT.parent / "F3.npy"
MODEL_PATH = ROOT / "check1/pytorch_baseline/best.pth"
SAVE_DIR = ROOT / "results/F3"


def main():

    start = time.time()

    # 1. Initialize the device
    device = torch.device("cuda:0")

    print("GPU:", torch.cuda.get_device_name(0))

    SAVE_DIR.mkdir(parents=True, exist_ok=True)

    # 2. Load the F3 seismic data
    gx = np.load(DATA_PATH).astype(np.float32)

    print("原始地震体尺寸:", gx.shape)

    assert gx.shape == (512, 384, 128)
    assert np.isfinite(gx).all()

    # 3. Apply z-score normalization
    gm = gx.mean()
    gs = gx.std()

    assert gs > 0

    gx = (gx - gm) / gs

    # 4. Reorder the axes to match the original training convention
    gx = np.transpose(gx, (2, 1, 0))

    X = torch.from_numpy(gx.copy())
    X = X.unsqueeze(0).unsqueeze(0)
    X = X.to(device)

    print("网络输入尺寸:", X.shape)

    # 5. Load the best checkpoint
    model = FaultUNet().to(device)

    model.load_state_dict(
        torch.load(MODEL_PATH, map_location=device,
                   weights_only=True)
    )

    model.eval()

    print("最佳模型加载成功")

    # 6. Predict faults in the 3D volume
    with torch.inference_mode():

        prediction = model(X)

    print("网络输出尺寸:", prediction.shape)

    # 7. Restore the original axis order
    fp = prediction[0, 0].cpu().numpy()
    fp = np.transpose(fp, (2, 1, 0))
    fp = np.ascontiguousarray(fp, dtype=np.float32)

    assert fp.shape == (512, 384, 128)
    assert np.isfinite(fp).all()

    # 8. Save the fault probability volume
    save_path = SAVE_DIR / "F3_fault.npy"
    np.save(save_path, fp)

    print("最终概率体尺寸:", fp.shape)
    print("最小概率:", fp.min())
    print("最大概率:", fp.max())
    print("平均概率:", fp.mean())
    print("预测断层体素比例:", (fp >= 0.5).mean())

    print("峰值显存(GB):",
          torch.cuda.max_memory_allocated() / 1024**3)

    print("推理耗时(s):", time.time() - start)
    print("结果保存至:", save_path)


if __name__ == "__main__":
    main()

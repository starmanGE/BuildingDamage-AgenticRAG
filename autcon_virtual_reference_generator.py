"""
AutCon Virtual Reference Generator
===================================
基于 Stable Diffusion Inpainting 的建筑结构损伤评估管道：
  1. 用 YOLO 标签做损伤区域 inpainting，生成"虚拟参照图"
  2. 结合 L1 / SSIM / LPIPS 计算可见损伤指标 D_vis
  3. 综合几何占比 R_geo 与损伤/构件权重，计算 Damage Index (DI)
  4. 输出四联 SVG 图、统计表格、敏感性分析与混淆矩阵

用法:
    python autcon_virtual_reference_generator.py \
        --img_dir ./data/images \
        --dmg_label_dir ./data/labels/damage \
        --comp_label_dir ./data/labels/component \
        --human_label_path ./data/ground_truth.csv \
        --output_dir ./output

依赖:
    pip install torch diffusers lpips scikit-image opencv-python pandas \
                matplotlib seaborn scikit-learn tqdm pillow
"""

import os
import sys
import site
import time
import argparse
import pathlib
import warnings
warnings.filterwarnings('ignore')

import torch
import numpy as np
import cv2
import pandas as pd
from PIL import Image
from tqdm import tqdm

# --- 可选镜像加速 ---
# os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

# =========================================================================
# 导入第三方库（含本地 fallback）
# =========================================================================
import lpips
from skimage.metrics import structural_similarity as ssim

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix

try:
    from diffusers import AutoPipelineForInpainting
except ImportError:
    sys.path.append(site.getsitepackages()[0])
    from diffusers import AutoPipelineForInpainting


# =========================================================================
# 1. 出版物级别绘图配置 (Times New Roman + SVG 文字转路径)
# =========================================================================
def set_publication_style():
    """Configure matplotlib for publication-quality SVG output."""
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['Times New Roman']
    plt.rcParams['mathtext.fontset'] = 'custom'
    plt.rcParams['mathtext.rm'] = 'Times New Roman'
    plt.rcParams['mathtext.it'] = 'Times New Roman:italic'
    plt.rcParams['mathtext.bf'] = 'Times New Roman:bold'

    plt.rcParams['font.size'] = 8
    plt.rcParams['axes.titlesize'] = 8
    plt.rcParams['axes.labelsize'] = 8
    plt.rcParams['xtick.labelsize'] = 7
    plt.rcParams['ytick.labelsize'] = 7
    plt.rcParams['legend.fontsize'] = 7
    plt.rcParams['lines.linewidth'] = 1.2
    plt.rcParams['axes.linewidth'] = 1.0

    plt.rcParams['savefig.format'] = 'svg'
    plt.rcParams['svg.fonttype'] = 'path'
    plt.rcParams['savefig.bbox'] = 'tight'
    plt.rcParams['savefig.pad_inches'] = 0.02


set_publication_style()


# =========================================================================
# 2. 默认配置 — 请根据你的数据集修改路径与参数
# =========================================================================
PROJECT_ROOT = pathlib.Path(__file__).resolve().parent

DEFAULT_CONFIG = {
    # --- 路径（默认指向项目 data/ 和 output/ 子目录）---
    "img_dir":          str(PROJECT_ROOT / "data" / "images"),
    "dmg_label_dir":    str(PROJECT_ROOT / "data" / "labels" / "damage"),
    "comp_label_dir":   str(PROJECT_ROOT / "data" / "labels" / "component"),
    "human_label_path": str(PROJECT_ROOT / "data" / "ground_truth.csv"),
    "output_dir":       str(PROJECT_ROOT / "output"),

    "RUN_GENERATION": True,
    "SKIP_ALREADY_PROCESSED": True,
    "USE_TQDM": True,

    # --- Inpainting 提示词 ---
    "prompt": (
        "clean wall surface, smooth texture, matching background color, "
        "high quality, 8k, architectural detail"
    ),
    "negative_prompt": (
        "cracks, damage, holes, dark patches, shadows, distortion, blur, "
        "artifacts, low quality, grey blobs, text, watermark"
    ),

    # --- 多 Seed 融合（减小随机性）---
    "USE_MULTI_SEED_INPAINT": False,
    "INPAINT_SEEDS": [42, 52, 62],
    "SINGLE_INPAINT_SEED": 42,
    "MULTI_SEED_SAVE_SEPARATE": False,
    "MULTI_SEED_OUTPUT_ROOT": str(PROJECT_ROOT / "output" / "diffseed"),

    # --- 损伤类型权重 — 请根据你的数据集标定 ---
    "init_weights": {
        'scaling': 1.0,
        'Honeycomb-concrete': 1.0,
        'crack': 1.0,
        'spalling': 1.0,
        'exposed_rebar': 1.0,
    },

    # --- 构件重要性权重 — 请根据你的应用场景调整 ---
    "comp_weights": {
        'column': 1.0,
        'beam': 1.0,
        'slab': 1.0,
        'wall': 1.0,
    },

    # --- 损伤等级判定阈值 — 请根据你的数据集标定 ---
    "thresholds": [20.0, 50.0, 100.0],

    # --- 类别映射 ---
    "comp_classes": {
        0: 'beam', 1: 'column', 2: 'slab', 3: 'wall',
        4: 'staircase', 5: 'door', 6: 'window', 7: 'ceiling',
    },
    "dmg_classes": {
        0: 'crack', 1: 'spalling', 2: 'scaling',
        3: 'exposed_rebar', 4: 'Honeycomb-concrete',
    },
}


def build_config(args: argparse.Namespace) -> dict:
    """Merge CLI arguments into config dict."""
    cfg = DEFAULT_CONFIG.copy()
    for key in ("img_dir", "dmg_label_dir", "comp_label_dir",
                "human_label_path", "output_dir"):
        val = getattr(args, key, None)
        if val is not None:
            cfg[key] = str(pathlib.Path(val).resolve())
    if args.no_tqdm:
        cfg["USE_TQDM"] = False
    if args.multi_seed:
        cfg["USE_MULTI_SEED_INPAINT"] = True
        cfg["MULTI_SEED_SAVE_SEPARATE"] = True
    if args.seed is not None:
        cfg["SINGLE_INPAINT_SEED"] = args.seed
        cfg["INPAINT_SEEDS"] = [args.seed]
    return cfg


# =========================================================================
# 3. 生成模块
# =========================================================================
class VirtualReferenceGenerator:
    """用 Stable Diffusion Inpainting 生成虚拟参照图并计算 Damage Index."""

    def __init__(self, config: dict):
        self.config = config
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.generated_output_dirs = []
        self.pipe = None
        self.loss_fn_vgg = None

        if self.config["RUN_GENERATION"]:
            self._load_models()

    # ------------------------------------------------------------------
    def _load_models(self) -> None:
        """加载 SD Inpainting 管道与 LPIPS 评估模型."""
        print(">>> [Step 1] Loading AI models ...")
        model_id = "runwayml/stable-diffusion-inpainting"

        dtype = torch.float16 if self.device == "cuda" else torch.float32
        variant = "fp16" if self.device == "cuda" else None

        self.pipe = AutoPipelineForInpainting.from_pretrained(
            model_id,
            torch_dtype=dtype,
            variant=variant,
            safety_checker=None,
            requires_safety_checker=False,
        ).to(self.device)
        self.pipe.set_progress_bar_config(disable=True)
        print("    [OK] SD Inpainting loaded")

        self.loss_fn_vgg = lpips.LPIPS(net='vgg').to(self.device)
        print("    [OK] LPIPS (VGG) loaded")

    # ------------------------------------------------------------------
    # YOLO 标签 → 掩码
    # ------------------------------------------------------------------
    @staticmethod
    def yolo_to_masks(txt_path: str, width: int, height: int) -> dict:
        """Parse YOLO-format segmentation label into per-class binary masks."""
        masks = {}
        if not os.path.exists(txt_path):
            return masks
        with open(txt_path, 'r') as f:
            lines = f.readlines()
        for line in lines:
            parts = list(map(float, line.strip().split()))
            cls_id = int(parts[0])
            coords = parts[1:]
            points = []
            for i in range(0, len(coords), 2):
                x = int(coords[i] * width)
                y = int(coords[i + 1] * height)
                points.append([x, y])
            mask = np.zeros((height, width), dtype=np.uint8)
            if len(points) >= 3:
                cv2.fillPoly(mask, [np.array(points, dtype=np.int32)], 255)
            masks.setdefault(cls_id, []).append(mask)
        return masks

    # ------------------------------------------------------------------
    # 损伤等级判定
    # ------------------------------------------------------------------
    def get_damage_level(self, di_value: float):
        """Map DI value to severity level using configured thresholds."""
        t1, t2, t3 = self.config["thresholds"]
        if di_value < t1:
            return 0, "L0"
        elif di_value < t2:
            return 1, "L1"
        elif di_value < t3:
            return 2, "L2"
        else:
            return 3, "L3"

    # ------------------------------------------------------------------
    # D_vis 计算  (L1 + SSIM + LPIPS)
    # ------------------------------------------------------------------
    def calculate_d_vis(self, img_original, img_restored, mask):
        """Compute visible damage metric from original/restored pair."""
        diff_abs = np.abs(img_original - img_restored)
        mask_binary = mask / 255.0
        mask_sum = np.sum(mask_binary)
        if mask_sum == 0:
            return 0, 0, 0, 0

        # L1
        l1_score = np.sum(diff_abs * mask_binary[..., None]) / (mask_sum * 3 + 1e-6)

        # SSIM & LPIPS (cropped region)
        ssim_score = 0.0
        lpips_score = 0.0
        y, x = np.where(mask > 0)
        if len(y) > 0:
            y1, y2 = max(0, np.min(y) - 20), min(img_original.shape[0], np.max(y) + 20)
            x1, x2 = max(0, np.min(x) - 20), min(img_original.shape[1], np.max(x) + 20)
            crop_orig = img_original[y1:y2, x1:x2]
            crop_rest = img_restored[y1:y2, x1:x2]
            if crop_orig.shape[0] > 7 and crop_orig.shape[1] > 7:
                ssim_val = ssim(crop_orig, crop_rest, channel_axis=2, data_range=1.0)
                ssim_score = 1.0 - ssim_val

                t_orig = (torch.from_numpy(
                    cv2.resize(crop_orig, (64, 64))
                ).permute(2, 0, 1).unsqueeze(0).float().to(self.device) * 2 - 1)
                t_rest = (torch.from_numpy(
                    cv2.resize(crop_rest, (64, 64))
                ).permute(2, 0, 1).unsqueeze(0).float().to(self.device) * 2 - 1)
                with torch.no_grad():
                    lpips_val = self.loss_fn_vgg(t_orig, t_rest)
                lpips_score = lpips_val.item()

        beta = [0.2, 0.3, 0.5]
        d_vis = beta[0] * l1_score + beta[1] * ssim_score + beta[2] * lpips_score
        return d_vis, l1_score, ssim_score, lpips_score

    # ------------------------------------------------------------------
    # 可视化辅助
    # ------------------------------------------------------------------
    @staticmethod
    def generate_segmentation_map(height, width, comp_masks_dict,
                                   dmg_masks_dict, dmg_annotations=None,
                                   comp_classes=None):
        """Render semantic segmentation overlay."""
        if comp_classes is None:
            comp_classes = {}
        COMP_COLORS = {
            0: (132, 167, 27), 1: (179, 119, 23), 2: (73, 126, 189),
            3: (13, 178, 235), 4: (247, 221, 201), 5: (166, 85, 91),
            6: (190, 188, 178), 7: (226, 225, 224),
        }
        canvas = np.zeros((height, width, 3), dtype=np.uint8)

        for cls_id, mask_list in comp_masks_dict.items():
            color = COMP_COLORS.get(cls_id, (200, 200, 200))
            for mask in mask_list:
                contours, _ = cv2.findContours(
                    mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(canvas, contours, -1, color, -1)

        for mask_list in dmg_masks_dict.values():
            for mask in mask_list:
                contours, _ = cv2.findContours(
                    mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(canvas, contours, -1, (0, 0, 255), -1)
                cv2.drawContours(canvas, contours, -1, (255, 255, 255), 1)

        if dmg_annotations:
            for anno in dmg_annotations:
                mask, text = anno['mask'], anno['text']
                M = cv2.moments(mask)
                if M["m00"] == 0:
                    continue
                cX, cY = int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])
                (tw, th), _ = cv2.getTextSize(
                    text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                tx = max(10, min(cX - 50, width - tw - 10))
                ty = max(th + 10, min(cY, height - 10))
                cv2.rectangle(canvas, (tx, ty - th - 5),
                              (tx + tw, ty + 5), (0, 0, 0), -1)
                cv2.putText(canvas, text, (tx, ty),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                            (255, 255, 255), 2)
        return canvas

    @staticmethod
    def generate_heatmap(img_orig_bgr, img_restored_bgr, global_mask):
        """Generate difference heatmap over masked region."""
        diff = cv2.absdiff(img_orig_bgr, img_restored_bgr)
        diff_gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
        diff_norm = np.clip(diff_gray * 2.0, 0, 255).astype(np.uint8)
        heatmap = cv2.applyColorMap(diff_norm, cv2.COLORMAP_JET)
        mask_3c = cv2.cvtColor(global_mask, cv2.COLOR_GRAY2BGR)
        bg = (img_orig_bgr * 0.3).astype(np.uint8)
        result = np.where(mask_3c > 0, heatmap, bg)
        return result, 0, 255

    # ------------------------------------------------------------------
    # 主运行入口
    # ------------------------------------------------------------------
    def run(self, _internal: bool = False) -> bool:
        """Execute the full generation + evaluation pipeline."""
        cfg = self.config
        if not cfg["RUN_GENERATION"]:
            return True

        # ----- 多 seed 外层循环 -----
        if (not _internal and cfg.get("USE_MULTI_SEED_INPAINT", False)
                and cfg.get("MULTI_SEED_SAVE_SEPARATE", True)):
            seeds = [int(s) for s in cfg.get("INPAINT_SEEDS", [42, 52, 62])]
            root_dir = cfg.get("MULTI_SEED_OUTPUT_ROOT", cfg["output_dir"])
            os.makedirs(root_dir, exist_ok=True)

            backup = {
                "output_dir": cfg["output_dir"],
                "use_multi": cfg.get("USE_MULTI_SEED_INPAINT", False),
                "single_seed": cfg.get("SINGLE_INPAINT_SEED", 42),
            }
            self.generated_output_dirs = []
            ok_all = True
            try:
                for s in seeds:
                    out_dir_s = os.path.join(root_dir, f"seed_{int(s)}")
                    os.makedirs(out_dir_s, exist_ok=True)
                    print(f"\n>>> [Multi-Seed] seed={int(s)} -> {out_dir_s}")
                    cfg["output_dir"] = out_dir_s
                    cfg["USE_MULTI_SEED_INPAINT"] = False
                    cfg["SINGLE_INPAINT_SEED"] = int(s)
                    ok_all = ok_all and self.run(_internal=True)
                    self.generated_output_dirs.append(out_dir_s)
            finally:
                cfg["output_dir"] = backup["output_dir"]
                cfg["USE_MULTI_SEED_INPAINT"] = backup["use_multi"]
                cfg["SINGLE_INPAINT_SEED"] = backup["single_seed"]
            return ok_all

        # ----- 单 seed 主流程 -----
        os.makedirs(cfg["output_dir"], exist_ok=True)
        img_files = [f for f in os.listdir(cfg["img_dir"])
                     if f.lower().endswith((".jpg", ".jpeg", ".png"))]
        results = []
        timing_records = []
        no_mask_records = []
        run_start = time.perf_counter()

        # 读取已有结果（增量模式）
        existing_path = os.path.join(cfg["output_dir"], "Final_Results.xlsx")
        existing_df = None
        if os.path.exists(existing_path):
            try:
                existing_df = pd.read_excel(existing_path)
                print(f">>> [Info] Loaded {len(existing_df)} existing results")
            except Exception as e:
                print(f"  Warning: cannot read existing results: {e}")

        # 跳过已处理图片
        processed = set()
        if cfg.get("SKIP_ALREADY_PROCESSED", True):
            for fname in os.listdir(cfg["output_dir"]):
                if fname.startswith("Fig4_") and fname.endswith("_WITH_DI.svg"):
                    stem = fname[len("Fig4_"):-len("_WITH_DI.svg")]
                    paired = os.path.join(cfg["output_dir"],
                                          f"Fig4_{stem}_NO_DI.svg")
                    if os.path.exists(paired):
                        processed.add(stem)

        pending = [f for f in img_files
                   if os.path.splitext(f)[0] not in processed]
        skipped = [f for f in img_files
                   if os.path.splitext(f)[0] in processed]
        print(f">>> [Incremental] Total: {len(img_files)} | "
              f"Skipped: {len(skipped)} | Pending: {len(pending)}")
        for f in skipped:
            timing_records.append(
                {"Image": f, "Process_Time_s": 0.0,
                 "Status": "skip_already_processed"})

        total = len(pending)
        if total == 0:
            print(">>> Nothing to process.")
            return True

        print(f"\n>>> [Step 2] Processing {total} image(s) ...")
        iter_obj = tqdm(pending) if cfg.get("USE_TQDM", False) else pending

        try:
            for idx, filename in enumerate(iter_obj, start=1):
                t_start = time.perf_counter()
                status = "ok"
                stem = os.path.splitext(filename)[0]

                img_path = os.path.join(cfg["img_dir"], filename)
                dmg_txt = os.path.join(cfg["dmg_label_dir"], stem + ".txt")
                comp_txt = os.path.join(cfg["comp_label_dir"], stem + ".txt")

                # 加载 & 缩放
                pil_raw = Image.open(img_path).convert("RGB")
                W, H = pil_raw.size
                scale = min(1.0, 1024 / max(W, H))
                nW, nH = int(W * scale) // 8 * 8, int(H * scale) // 8 * 8
                pil_img = pil_raw.resize((nW, nH), Image.Resampling.LANCZOS)
                np_img = np.array(pil_img) / 255.0

                dmg_masks = self.yolo_to_masks(dmg_txt, nW, nH)
                comp_masks = self.yolo_to_masks(comp_txt, nW, nH)

                if not dmg_masks:
                    reason = ("missing_damage_label_file"
                              if not os.path.exists(dmg_txt)
                              else "empty_or_invalid_damage_label")
                    no_mask_records.append(
                        {"Image": filename, "Damage_Label_Path": dmg_txt,
                         "Reason": reason})
                    elapsed = time.perf_counter() - t_start
                    timing_records.append(
                        {"Image": filename, "Process_Time_s": elapsed,
                         "Status": "skip_no_damage"})
                    self._log_timing(idx, total, filename, elapsed,
                                     timing_records)
                    continue

                # 全局损伤掩码
                global_mask = np.zeros((nH, nW), dtype=np.uint8)
                for ml in dmg_masks.values():
                    for m in ml:
                        global_mask = cv2.bitwise_or(global_mask, m)
                global_mask = cv2.dilate(
                    global_mask, np.ones((9, 9), np.uint8), iterations=2)
                pil_mask = Image.fromarray(global_mask).convert("L")

                # ----- Inpainting -----
                try:
                    if cfg.get("USE_MULTI_SEED_INPAINT", False):
                        seeds = [int(s) for s in cfg.get("INPAINT_SEEDS",
                                                         [42, 52, 62])]
                        np_list = []
                        for s in seeds:
                            gen = torch.Generator(
                                device=self.device).manual_seed(int(s))
                            out = self.pipe(
                                prompt=cfg["prompt"],
                                negative_prompt=cfg["negative_prompt"],
                                image=pil_img, mask_image=pil_mask,
                                height=nH, width=nW,
                                num_inference_steps=25, strength=1.0,
                                generator=gen,
                            ).images[0]
                            out = out.resize((nW, nH),
                                             Image.Resampling.LANCZOS)
                            np_list.append(
                                np.array(out, dtype=np.float32) / 255.0)
                        np_restored = np.clip(
                            np.mean(np.stack(np_list, axis=0), axis=0),
                            0.0, 1.0)
                        restored = Image.fromarray(
                            (np_restored * 255).astype(np.uint8))
                    else:
                        seed = int(cfg.get("SINGLE_INPAINT_SEED", 42))
                        gen = torch.Generator(
                            device=self.device).manual_seed(seed)
                        restored = self.pipe(
                            prompt=cfg["prompt"],
                            negative_prompt=cfg["negative_prompt"],
                            image=pil_img, mask_image=pil_mask,
                            height=nH, width=nW,
                            num_inference_steps=25, strength=1.0,
                            generator=gen,
                        ).images[0]
                        restored = restored.resize(
                            (nW, nH), Image.Resampling.LANCZOS)
                        np_restored = np.array(restored) / 255.0
                except Exception as e:
                    status = f"failed: {str(e)[:80]}"
                    elapsed = time.perf_counter() - t_start
                    timing_records.append(
                        {"Image": filename, "Process_Time_s": elapsed,
                         "Status": status})
                    print(f"  Error: {e}")
                    self._log_timing(idx, total, filename, elapsed,
                                     timing_records)
                    continue

                # ----- DI 计算 & 标注 -----
                dmg_annotations = []
                for d_cls, d_mlist in dmg_masks.items():
                    d_name = cfg["dmg_classes"].get(d_cls, "unknown")
                    weight = cfg["init_weights"].get(d_name, 1.0)

                    for d_mask in d_mlist:
                        d_area = np.sum(d_mask > 0)
                        best_area = nW * nH
                        comp_weight = 1.0

                        for c_cls, c_mlist in comp_masks.items():
                            for c_mask in c_mlist:
                                ov = np.sum(cv2.bitwise_and(d_mask, c_mask))
                                if ov > 0:  # use first overlapping component
                                    best_area = max(np.sum(c_mask > 0), 1)
                                    c_name = cfg["comp_classes"].get(
                                        c_cls, "unknown")
                                    comp_weight = cfg["comp_weights"].get(
                                        c_name, 1.0)
                                    break

                        r_geo = d_area / (best_area + 1e-6)
                        d_vis, l1, ss, lp = self.calculate_d_vis(
                            np_img, np_restored, d_mask)
                        final_di = (weight * comp_weight
                                    * (d_vis + 0.5 * r_geo) * 100)
                        lvl_num, lvl_str = self.get_damage_level(final_di)

                        dmg_annotations.append(
                            {"mask": d_mask,
                             "text": f"{d_name}: DI={final_di:.1f} [{lvl_str}]"})
                        results.append({
                            "Image": filename, "Damage": d_name,
                            "Final_DI": final_di, "Level": lvl_num,
                            "Weight": weight, "Comp_Weight": comp_weight,
                            "R_geo": r_geo, "D_vis": d_vis,
                        })

                # ----- 生成四联 SVG -----
                col1 = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
                col3 = cv2.cvtColor(np.array(restored), cv2.COLOR_RGB2BGR)
                col4, vmin, vmax = self.generate_heatmap(
                    col1, col3, global_mask)
                col2_di = self.generate_segmentation_map(
                    nH, nW, comp_masks, dmg_masks, dmg_annotations,
                    cfg["comp_classes"])
                col2_clean = self.generate_segmentation_map(
                    nH, nW, comp_masks, dmg_masks, None,
                    cfg["comp_classes"])

                self._save_quad(cfg["output_dir"], stem,
                                col1, col2_di, col3, col4, vmin, vmax,
                                suffix="WITH_DI")
                self._save_quad(cfg["output_dir"], stem,
                                col1, col2_clean, col3, col4, vmin, vmax,
                                suffix="NO_DI")

                elapsed = time.perf_counter() - t_start
                timing_records.append(
                    {"Image": filename, "Process_Time_s": elapsed,
                     "Status": status})
                self._log_timing(idx, total, filename, elapsed,
                                 timing_records)

        except KeyboardInterrupt:
            print("\n  Interrupted — saving partial results ...")
        finally:
            if cfg.get("USE_TQDM", False) and hasattr(iter_obj, "close"):
                iter_obj.close()

        # ----- 保存结果 -----
        new_df = pd.DataFrame(results)
        if existing_df is not None and not existing_df.empty:
            merged = pd.concat([existing_df, new_df], ignore_index=True)
            if "Image" in merged.columns and "Damage" in merged.columns:
                merged = merged.drop_duplicates(
                    subset=["Image", "Damage"], keep="last")
            merged.to_excel(existing_path, index=False)
        else:
            new_df.to_excel(existing_path, index=False)

        if timing_records:
            tdf = pd.DataFrame(timing_records)
            tdf.to_excel(os.path.join(cfg["output_dir"],
                                       "Image_Processing_Timing.xlsx"),
                         index=False)
            if no_mask_records:
                ndf = pd.DataFrame(no_mask_records)
                ndf.to_csv(os.path.join(cfg["output_dir"],
                                         "Skipped_NoMask_Details.csv"),
                           index=False, encoding="utf-8-sig")

            ok_df = tdf[tdf["Status"] == "ok"]
            avg_ok = (ok_df["Process_Time_s"].mean()
                      if len(ok_df) > 0
                      else tdf["Process_Time_s"].mean())
            total_elapsed = time.perf_counter() - run_start
            pd.DataFrame([{
                "Total_Images": len(img_files),
                "Processed_OK": int((tdf["Status"] == "ok").sum()),
                "Skipped_Already": int(
                    (tdf["Status"] == "skip_already_processed").sum()),
                "Skipped_No_Damage": int(
                    (tdf["Status"] == "skip_no_damage").sum()),
                "Failed": int(
                    tdf["Status"].astype(str).str.startswith("failed").sum()),
                "Average_Time_s_per_Image": float(avg_ok),
                "Total_Runtime_s": total_elapsed,
            }]).to_excel(
                os.path.join(cfg["output_dir"], "Runtime_Summary.xlsx"),
                index=False)

        return True

    # ------------------------------------------------------------------
    # 内部辅助
    # ------------------------------------------------------------------
    @staticmethod
    def _save_quad(out_dir, stem, col1, col2, col3, col4,
                   vmin, vmax, suffix):
        """Save 1x4 panel figure as SVG."""
        from matplotlib.cm import ScalarMappable
        from matplotlib.colors import Normalize

        fig = plt.figure(figsize=(7.48, 3.5), dpi=300)
        titles = ["(a) Raw Input", "(b) Semantic Masks",
                  "(c) Virtual Reference", "(d) Diff Heatmap"]
        images = [
            cv2.cvtColor(col1, cv2.COLOR_BGR2RGB),
            cv2.cvtColor(col2, cv2.COLOR_BGR2RGB),
            cv2.cvtColor(col3, cv2.COLOR_BGR2RGB),
            cv2.cvtColor(col4, cv2.COLOR_BGR2RGB),
        ]
        axes = []
        for i in range(4):
            ax = plt.subplot(1, 4, i + 1)
            ax.imshow(images[i])
            ax.set_title(titles[i], fontsize=8, pad=4, family="serif")
            ax.axis("off")
            axes.append(ax)

        norm = Normalize(vmin=vmin, vmax=vmax)
        sm = ScalarMappable(cmap="jet", norm=norm)
        sm.set_array([])
        plt.subplots_adjust(left=0.01, right=0.88, top=0.92,
                            bottom=0.01, wspace=0.02)
        ax4_pos = axes[3].get_position()
        cbar_ax = fig.add_axes(
            [0.90, ax4_pos.y0, 0.015, ax4_pos.height])
        cbar = fig.colorbar(sm, cax=cbar_ax, orientation="vertical")
        cbar.ax.tick_params(labelsize=7)
        cbar.set_label("Intensity", fontsize=7, family="serif")

        fname = f"Fig4_{stem}_{suffix}.svg"
        plt.savefig(os.path.join(out_dir, fname),
                    format="svg", bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)

    @staticmethod
    def _log_timing(idx, total, filename, elapsed, records):
        avg_t = (np.mean([r["Process_Time_s"] for r in records])
                 if records else 0.0)
        eta = avg_t * max(0, total - idx)
        print(f"[{idx}/{total}] {filename} | "
              f"{elapsed:.1f}s | avg {avg_t:.1f}s | ETA {eta/60:.1f}min")


# =========================================================================
# 4. 可视化模块
# =========================================================================
class ResultVisualizer:
    """Post-hoc visualization: sensitivity curves, confusion matrix."""

    def __init__(self, output_dir: str, human_label_path: str,
                 config: dict):
        self.output_dir = output_dir
        self.human_label_path = human_label_path
        self.config = config
        self.file_path = os.path.join(output_dir, "Final_Results.xlsx")

    def load_and_plot(self) -> None:
        if not os.path.exists(self.file_path):
            print(f"  Skip viz: {self.file_path} not found")
            return

        df_raw = pd.read_excel(self.file_path)
        try:
            df_human = pd.read_csv(self.human_label_path, encoding='utf-8')
        except UnicodeDecodeError:
            df_human = pd.read_csv(self.human_label_path, encoding='gbk')

        df_raw.columns = [str(c).strip() for c in df_raw.columns]
        df_human.columns = [str(c).strip() for c in df_human.columns]

        # ---- 列名自动适配 ----
        def _pick(cols, candidates):
            for c in candidates:
                if c in cols:
                    return c
            return None

        def _norm_level(s):
            if isinstance(s, pd.DataFrame):
                s = s.iloc[:, 0]
            txt = s.astype(str).str.strip().str.upper()
            txt = txt.replace({'L0': '0', 'L1': '1', 'L2': '2', 'L3': '3',
                               'I': '0', 'II': '1', 'III': '2', 'IV': '3'})
            return pd.to_numeric(txt, errors='coerce')

        if 'Damage' in df_raw.columns:
            df_raw.rename(columns={'Damage': 'Damage_Type'}, inplace=True)

        level_col = _pick(df_human.columns,
                          ['Human_Level', 'Level', 'Human_Label', 'level'])
        if level_col is None:
            print("  Warning: no level column in human labels")
            return

        if 'Image' not in df_human.columns:
            alt = _pick(df_human.columns,
                        ['image', 'Image_Name', 'image_name', 'File', 'Filename'])
            if alt:
                df_human.rename(columns={alt: 'Image'}, inplace=True)
        if 'Image' not in df_raw.columns or 'Image' not in df_human.columns:
            print("  Warning: missing 'Image' column")
            return

        df_human = (df_human[['Image', level_col]].copy()
                    .rename(columns={level_col: 'Human_Level'}))
        df = pd.merge(df_raw, df_human, on='Image', how='inner')
        df = df.loc[:, ~df.columns.duplicated()].copy()

        di_col = _pick(df.columns,
                       ['Final_DI', 'Final_DI_x', 'Final_DI_y', 'DI', 'S'])
        hl_col = _pick(df.columns,
                       ['Human_Level', 'Human_Level_x', 'Human_Level_y', 'Level'])
        if di_col is None or hl_col is None:
            print("  Warning: cannot identify DI/Human_Level columns")
            return

        df['Final_DI'] = pd.to_numeric(df[di_col], errors='coerce')
        df['Human_Level'] = _norm_level(df[hl_col])
        df = df.dropna(subset=['Final_DI', 'Human_Level'])
        df['Human_Level'] = df['Human_Level'].astype(int)
        if df.empty:
            print("  Warning: no valid data after cleaning")
            return

        agg = df.groupby('Image').agg(
            {'Final_DI': 'max', 'Human_Level': 'first'}).reset_index()

        # ---- 自动阈值优化 ----
        cfg = self.config
        print(">>> [Optimize] Grid-searching best thresholds ...")
        di_vals = agg['Final_DI'].values
        labels = agg['Human_Level'].values
        best_acc, best_t = 0, cfg["thresholds"]

        for t1 in np.linspace(10, 30, 20):
            for t2 in np.linspace(40, 70, 20):
                for t3 in np.linspace(70, 120, 20):
                    if t1 >= t2 or t2 >= t3:
                        continue
                    pred = np.zeros_like(di_vals, dtype=int)
                    pred[di_vals > t1] = 1
                    pred[di_vals > t2] = 2
                    pred[di_vals > t3] = 3
                    acc = accuracy_score(labels, pred)
                    if acc > best_acc:
                        best_acc, best_t = acc, [t1, t2, t3]

        t1, t2, t3 = best_t
        print(f"  Best: T1={t1:.1f} T2={t2:.1f} T3={t3:.1f} "
              f"(Acc={best_acc*100:.2f}%)")
        agg['Pred'] = 0
        agg.loc[agg['Final_DI'] > t1, 'Pred'] = 1
        agg.loc[agg['Final_DI'] > t2, 'Pred'] = 2
        agg.loc[agg['Final_DI'] > t3, 'Pred'] = 3
        df['Refined_Label'] = df['Image'].map(
            dict(zip(agg['Image'], agg['Human_Level'])))

        # ---- 敏感性曲线 ----
        out = self.output_dir
        UNIFORM_COLOR = '#2E75B6'
        ranges = {
            'Scaling': (np.linspace(0.15, 0.45, 9), 'scaling'),
            'Honeycomb': (np.linspace(0.40, 0.80, 9), 'Honeycomb-concrete'),
            'Crack': (np.linspace(1.5, 2.5, 11), 'crack'),
            'Spalling': (np.linspace(0.8, 1.5, 11), 'spalling'),
            'Exposed_Rebar': (np.linspace(3.0, 4.5, 11), 'exposed_rebar'),
        }
        with pd.ExcelWriter(os.path.join(out, "Sensitivity_Source_Data.xlsx")) as writer:
            for name, (w_range, key) in ranges.items():
                accs = []
                for w in w_range:
                    old_w = cfg["init_weights"][key]
                    base_val = df['Final_DI'] / old_w
                    new_di = base_val * w
                    temp = df.copy()
                    temp['S'] = new_di
                    res = temp.groupby('Image').agg(
                        {'S': 'max', 'Refined_Label': 'first'}).reset_index()
                    p = np.zeros_like(res['S'], dtype=int)
                    p[res['S'] > t1] = 1
                    p[res['S'] > t2] = 2
                    p[res['S'] > t3] = 3
                    accs.append(accuracy_score(res['Refined_Label'], p))

                pd.DataFrame(
                    {'Weight_X': w_range,
                     'Accuracy_Y': np.array(accs) * 100}
                ).to_excel(writer, sheet_name=name, index=False)

                plt.figure(figsize=(7, 6), dpi=300)
                plt.plot(w_range, np.array(accs) * 100,
                         marker='o', color=UNIFORM_COLOR,
                         linewidth=3.0, markersize=10)
                best_w = w_range[np.argmax(accs)]
                max_acc = max(accs) * 100
                plt.annotate(
                    f'Best $w$={best_w:.2f}',
                    xy=(best_w, max_acc), xytext=(0, 20),
                    textcoords='offset points', ha='center',
                    fontweight='bold', color=UNIFORM_COLOR,
                    bbox=dict(boxstyle='round,pad=0.3', fc='white',
                              ec=UNIFORM_COLOR, alpha=0.9, lw=2))
                plt.title(name.replace('_', ' '), fontweight='bold', pad=20)
                plt.xlabel("Weight ($w$)", fontweight='bold')
                plt.ylabel("Accuracy (%)", fontweight='bold')
                plt.grid(True, linestyle='--', alpha=0.5)
                span = w_range[-1] - w_range[0]
                plt.xlim(w_range[0] - span * 0.15,
                         w_range[-1] + span * 0.15)
                plt.ylim(min(accs) * 100 - 3, max(accs) * 100 + 6)
                plt.tight_layout()
                plt.savefig(os.path.join(out, f"Fig6_{name}.svg"),
                            format='svg', bbox_inches='tight')
                plt.close()

        # ---- 混淆矩阵 ----
        cm = confusion_matrix(agg['Human_Level'], agg['Pred'],
                              labels=[0, 1, 2, 3])
        lbls = ["I-Slight", "II-Moderate", "III-Severe", "IV-Critical"]
        pd.DataFrame(
            cm,
            index=[f"True_{l}" for l in lbls],
            columns=[f"Pred_{l}" for l in lbls],
        ).to_excel(os.path.join(out, "Confusion_Matrix_Data.xlsx"))

        plt.figure(figsize=(8, 7), dpi=300)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=lbls, yticklabels=lbls,
                    linewidths=2, linecolor='white', cbar=False,
                    annot_kws={"size": 20, "weight": "bold"})
        plt.xlabel("Predicted Severity Level", fontweight='bold', labelpad=15)
        plt.ylabel("Reference Severity Level", fontweight='bold', labelpad=15)
        acc_final = accuracy_score(agg['Human_Level'], agg['Pred'])
        plt.title(f"Confusion Matrix (Acc={acc_final*100:.1f}%)",
                  fontweight='bold', pad=20)
        plt.tight_layout()
        plt.savefig(os.path.join(out, "Fig5_Confusion.svg"),
                    format='svg', bbox_inches='tight')
        plt.close()


# =========================================================================
# 5. CLI 入口
# =========================================================================
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="AutCon Virtual Reference Generator")
    p.add_argument("--img_dir", help="Path to input images")
    p.add_argument("--dmg_label_dir", help="Path to YOLO damage labels")
    p.add_argument("--comp_label_dir", help="Path to YOLO component labels")
    p.add_argument("--human_label_path", help="Path to ground-truth CSV")
    p.add_argument("--output_dir", help="Output directory")
    p.add_argument("--no_tqdm", action="store_true",
                   help="Disable progress bar")
    p.add_argument("--multi_seed", action="store_true",
                   help="Enable multi-seed inpainting fusion")
    p.add_argument("--seed", type=int, default=None,
                   help="Single seed for inpainting (default: 42)")
    return p.parse_args()


def main():
    args = parse_args()
    config = build_config(args)

    # ---- 生成 ----
    import gc
    runner = VirtualReferenceGenerator(config)
    completed = runner.run()
    gen_dirs = getattr(runner, "generated_output_dirs", [])
    del runner
    torch.cuda.empty_cache()
    gc.collect()

    # ---- 可视化 ----
    if completed:
        dirs = gen_dirs if len(gen_dirs) > 1 else [
            gen_dirs[0] if gen_dirs else config["output_dir"]]
        for d in dirs:
            viz = ResultVisualizer(
                output_dir=d,
                human_label_path=config["human_label_path"],
                config=config,
            )
            viz.load_and_plot()
        print(f"\nDone. Output: {config['output_dir']}")
    else:
        print("\nInterrupted. Partial results saved.")


if __name__ == "__main__":
    main()

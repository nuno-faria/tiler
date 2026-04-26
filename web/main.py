import os
import sys
import uuid
import shutil
import traceback
import time
import zipfile
import io
from datetime import datetime
from pathlib import Path
from typing import Optional, List, Tuple, Dict, Any
from concurrent.futures import ThreadPoolExecutor, TimeoutError
import asyncio

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, BackgroundTasks, Request
from fastapi.responses import FileResponse, JSONResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).parent.parent))

import conf
import cv2
import numpy as np
from collections import defaultdict
import math

app = FastAPI(title="Tiler Web API", description="Web interface for the Tiler image mosaic tool")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = Path(__file__).parent / "uploads"
OUTPUT_DIR = Path(__file__).parent / "outputs"
WEB_TILES_DIR = Path(__file__).parent / "tiles"
PROJECT_TILES_DIR = Path(__file__).parent.parent / "tiles"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
WEB_TILES_DIR.mkdir(parents=True, exist_ok=True)

job_status: Dict[str, Dict[str, Any]] = {}
batch_job_status: Dict[str, Dict[str, Any]] = {}
history_records: List[Dict[str, Any]] = []
HISTORY_FILE = Path(__file__).parent / "history.json"
MAX_HISTORY_ITEMS = 50

SUPPORTED_IMAGE_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.tif'}

STYLE_PRESETS = {
    "default": {
        "name": "默认",
        "description": "标准配置，适用于大多数场景",
        "icon": "🎨",
        "config": {
            "color_depth": 32,
            "image_scale": 1.0,
            "resizing_scales": [0.5, 0.4, 0.3, 0.2, 0.1],
            "pixel_shift_x": 5,
            "pixel_shift_y": 5,
            "overlap_tiles": False,
            "pool_size": 4
        }
    },
    "vintage": {
        "name": "复古",
        "description": "低颜色深度，模拟复古像素艺术效果",
        "icon": "📷",
        "config": {
            "color_depth": 8,
            "image_scale": 1.0,
            "resizing_scales": [0.6, 0.4, 0.3, 0.2],
            "pixel_shift_x": 8,
            "pixel_shift_y": 8,
            "overlap_tiles": True,
            "pool_size": 4
        }
    },
    "pixel": {
        "name": "像素风",
        "description": "高分辨率瓦片，像素化艺术风格",
        "icon": "🕹️",
        "config": {
            "color_depth": 64,
            "image_scale": 1.0,
            "resizing_scales": [1.0, 0.8, 0.6, 0.4],
            "pixel_shift_x": 3,
            "pixel_shift_y": 3,
            "overlap_tiles": False,
            "pool_size": 4
        }
    },
    "minimal": {
        "name": "简约",
        "description": "大瓦片尺寸，简约现代风格",
        "icon": "◇",
        "config": {
            "color_depth": 16,
            "image_scale": 0.8,
            "resizing_scales": [0.8, 0.6, 0.4],
            "pixel_shift_x": 15,
            "pixel_shift_y": 15,
            "overlap_tiles": False,
            "pool_size": 4
        }
    },
    "detailed": {
        "name": "精细",
        "description": "高细节模式，处理时间较长但效果更佳",
        "icon": "🔍",
        "config": {
            "color_depth": 64,
            "image_scale": 1.5,
            "resizing_scales": [0.5, 0.4, 0.3, 0.2, 0.15, 0.1],
            "pixel_shift_x": 2,
            "pixel_shift_y": 2,
            "overlap_tiles": True,
            "pool_size": 8
        }
    },
    "quick": {
        "name": "快速预览",
        "description": "快速生成预览，适合测试效果",
        "icon": "⚡",
        "config": {
            "color_depth": 16,
            "image_scale": 0.5,
            "resizing_scales": [0.3, 0.2],
            "pixel_shift_x": 20,
            "pixel_shift_y": 20,
            "overlap_tiles": False,
            "pool_size": 4
        }
    }
}


class TilerConfig(BaseModel):
    color_depth: int = 32
    image_scale: float = 1.0
    resizing_scales: List[float] = [0.5, 0.4, 0.3, 0.2, 0.1]
    pixel_shift_x: int = 5
    pixel_shift_y: int = 5
    overlap_tiles: bool = False
    pool_size: int = 4


class GenTilesConfig(BaseModel):
    depth: int = 4
    rotations: List[int] = [0]


def is_image_file(file_path: str) -> bool:
    ext = Path(file_path).suffix.lower()
    return ext in SUPPORTED_IMAGE_EXTENSIONS


def safe_cv2_imread(file_path: str, flags: int = cv2.IMREAD_UNCHANGED) -> Optional[np.ndarray]:
    try:
        if not os.path.exists(file_path):
            print(f"[警告] 文件不存在: {file_path}")
            return None
        
        if os.path.isdir(file_path):
            print(f"[警告] 路径是文件夹，不是文件: {file_path}")
            return None
        
        if not is_image_file(file_path):
            print(f"[警告] 不支持的文件格式: {file_path}")
            return None
        
        img = cv2.imread(file_path, flags)
        
        if img is None:
            print(f"[错误] OpenCV 无法读取图片: {file_path}")
            print(f"[提示] 请检查文件权限、文件完整性或文件格式")
            return None
        
        return img
    except Exception as e:
        print(f"[异常] 读取图片时出错: {file_path}")
        print(f"[异常详情] {str(e)}")
        traceback.print_exc()
        return None


def color_quantization(img, n_colors):
    return np.round(img / 255 * n_colors) / n_colors * 255


def read_image_safe(path: str, mainImage: bool = False, color_depth: int = 32, image_scale: float = 1.0) -> Optional[np.ndarray]:
    print(f"[读取图片] {path}")
    
    img = safe_cv2_imread(path, cv2.IMREAD_UNCHANGED)
    
    if img is None:
        return None
    
    try:
        if len(img.shape) == 2:
            print(f"  - 图片格式: 灰度图 ({img.shape})")
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
        elif img.shape[2] == 3:
            print(f"  - 图片格式: BGR 3通道 ({img.shape})")
            img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
        elif img.shape[2] == 4:
            print(f"  - 图片格式: BGRA 4通道 ({img.shape})")
        else:
            print(f"[警告] 未知的图片通道数: {img.shape[2]}")
            return None
        
        img = color_quantization(img.astype('float'), color_depth)
        
        if mainImage:
            new_width = max(1, int(img.shape[1] * image_scale))
            new_height = max(1, int(img.shape[0] * image_scale))
            img = cv2.resize(img, (new_width, new_height))
            print(f"  - 缩放后尺寸: {img.shape}")
        
        return img.astype('uint8')
    except Exception as e:
        print(f"[异常] 处理图片时出错: {path}")
        print(f"[异常详情] {str(e)}")
        traceback.print_exc()
        return None


def resize_image_safe(img: np.ndarray, ratio: float) -> np.ndarray:
    if ratio <= 0:
        return img
    
    new_width = max(1, int(img.shape[1] * ratio))
    new_height = max(1, int(img.shape[0] * ratio))
    
    try:
        return cv2.resize(img, (new_width, new_height))
    except Exception as e:
        print(f"[警告] 缩放图片失败: {e}")
        return img


def mode_color(img, ignore_alpha=False):
    try:
        counter = defaultdict(int)
        total = 0
        for y in img:
            for x in y:
                if len(x) < 4 or ignore_alpha or x[3] != 0:
                    counter[tuple(x[:3])] += 1
                else:
                    counter[(-1, -1, -1)] += 1
                total += 1

        if total > 0:
            mode_color_val = max(counter, key=counter.get)
            if mode_color_val == (-1, -1, -1):
                return None, None
            else:
                return mode_color_val, counter[mode_color_val] / total
        else:
            return None, None
    except Exception as e:
        print(f"[异常] 计算颜色模式时出错: {e}")
        return None, None


def find_tile_folders_in_directory(base_path: Path, prefix: str = "") -> List[Dict[str, Any]]:
    folders = []
    
    if not base_path.exists() or not base_path.is_dir():
        return folders
    
    try:
        for item in base_path.iterdir():
            if item.is_dir():
                png_count = len(list(item.glob("*.png")))
                jpg_count = len(list(item.glob("*.jpg")))
                jpeg_count = len(list(item.glob("*.jpeg")))
                bmp_count = len(list(item.glob("*.bmp")))
                total_images = png_count + jpg_count + jpeg_count + bmp_count
                
                if total_images > 0:
                    folder_name = item.name
                    if prefix:
                        folder_name = f"{prefix}/{item.name}"
                    
                    folders.append({
                        "name": folder_name,
                        "path": str(item),
                        "image_count": total_images,
                        "is_subfolder": "/" in folder_name
                    })
                
                subfolders = find_tile_folders_in_directory(item, prefix=folder_name)
                folders.extend(subfolders)
    except Exception as e:
        print(f"[异常] 扫描文件夹时出错: {base_path}")
        print(f"[异常详情] {str(e)}")
    
    return folders


def find_all_image_files_in_folder(folder_path: str) -> List[str]:
    image_files = []
    
    if not os.path.exists(folder_path):
        print(f"[错误] 文件夹不存在: {folder_path}")
        return image_files
    
    if not os.path.isdir(folder_path):
        print(f"[错误] 路径不是文件夹: {folder_path}")
        return image_files
    
    try:
        for item in os.listdir(folder_path):
            item_path = os.path.join(folder_path, item)
            
            if os.path.isdir(item_path):
                sub_images = find_all_image_files_in_folder(item_path)
                image_files.extend(sub_images)
            elif is_image_file(item_path):
                image_files.append(item_path)
    except Exception as e:
        print(f"[异常] 查找图片文件时出错: {folder_path}")
        print(f"[异常详情] {str(e)}")
    
    return image_files


def load_tiles_safe(paths: List[str], color_depth: int = 32, resizing_scales: List[float] = [0.5, 0.4, 0.3, 0.2, 0.1]) -> Tuple[Dict, int]:
    tiles = defaultdict(list)
    total_loaded = 0
    total_skipped = 0
    
    print("=" * 50)
    print(f"[加载瓦片] 开始加载瓦片...")
    print(f"[加载瓦片] 颜色深度: {color_depth}")
    print(f"[加载瓦片] 缩放比例: {resizing_scales}")
    print("=" * 50)
    
    for path in paths:
        print(f"\n[处理路径] {path}")
        
        if not os.path.exists(path):
            print(f"[错误] 路径不存在: {path}")
            continue
        
        if os.path.isdir(path):
            image_files = find_all_image_files_in_folder(path)
            print(f"[发现图片] 在 {path} 中找到 {len(image_files)} 个图片文件")
            
            for img_idx, tile_path in enumerate(image_files):
                try:
                    if (img_idx + 1) % 100 == 0:
                        print(f"[进度] 处理第 {img_idx + 1}/{len(image_files)} 个瓦片...")
                    
                    tile = read_image_safe(tile_path, color_depth=color_depth)
                    
                    if tile is None:
                        print(f"[跳过] 无法读取瓦片: {tile_path}")
                        total_skipped += 1
                        continue
                    
                    mode, rel_freq = mode_color(tile, ignore_alpha=True)
                    
                    if mode is None or rel_freq is None:
                        print(f"[跳过] 无法计算颜色模式: {tile_path}")
                        total_skipped += 1
                        continue
                    
                    for scale in resizing_scales:
                        t = resize_image_safe(tile, scale)
                        res = tuple(t.shape[:2])
                        tiles[res].append({
                            'tile': t,
                            'mode': mode,
                            'rel_freq': rel_freq
                        })
                    
                    total_loaded += 1
                    
                except Exception as e:
                    print(f"[异常] 处理瓦片时出错: {tile_path}")
                    print(f"[异常详情] {str(e)}")
                    total_skipped += 1
                    continue
        else:
            print(f"[错误] 不是文件夹: {path}")
    
    print("\n" + "=" * 50)
    print(f"[加载完成] 成功加载: {total_loaded} 个瓦片")
    print(f"[加载完成] 跳过: {total_skipped} 个瓦片")
    print(f"[加载完成] 瓦片尺寸种类: {len(tiles)} 种")
    
    for res, tile_list in tiles.items():
        print(f"  - 尺寸 {res}: {len(tile_list)} 个瓦片")
    
    print("=" * 50)
    
    return tiles, total_loaded


def image_boxes(img, res, pixel_shift):
    try:
        if not pixel_shift:
            shift = np.flip(res)
        else:
            shift = pixel_shift

        boxes = []
        for y in range(0, img.shape[0], shift[1]):
            for x in range(0, img.shape[1], shift[0]):
                boxes.append({
                    'img': img[y:y + res[0], x:x + res[1]],
                    'pos': (x, y)
                })

        return boxes
    except Exception as e:
        print(f"[异常] 创建图片块时出错: {e}")
        traceback.print_exc()
        return []


def color_distance(c1, c2):
    try:
        c1_int = [int(x) for x in c1]
        c2_int = [int(x) for x in c2]
        return math.sqrt((c1_int[0] - c2_int[0]) ** 2 + (c1_int[1] - c2_int[1]) ** 2 + (c1_int[2] - c2_int[2]) ** 2)
    except Exception as e:
        print(f"[异常] 计算颜色距离时出错: {e}")
        return float('inf')


def most_similar_tile(box_mode_freq, tiles):
    try:
        if not box_mode_freq[0]:
            return (0, np.zeros(shape=tiles[0]['tile'].shape))
        else:
            min_distance = None
            min_tile_img = None
            for t in tiles:
                dist = (1 + color_distance(box_mode_freq[0], t['mode'])) / box_mode_freq[1]
                if min_distance is None or dist < min_distance:
                    min_distance = dist
                    min_tile_img = t['tile']
            return (min_distance, min_tile_img)
    except Exception as e:
        print(f"[异常] 查找最相似瓦片时出错: {e}")
        return (float('inf'), np.zeros(shape=tiles[0]['tile'].shape))


def get_processed_image_boxes_single_thread(
    image_path: str, 
    tiles: Dict, 
    color_depth: int = 32, 
    image_scale: float = 1.0, 
    pixel_shift: Tuple[int, int] = (5, 5),
    timeout_seconds: int = 300
) -> Tuple[List, Tuple]:
    start_time = time.time()
    
    print("\n" + "=" * 50)
    print("[处理图片] 开始处理源图片...")
    print(f"[处理图片] 图片路径: {image_path}")
    print(f"[处理图片] 颜色深度: {color_depth}")
    print(f"[处理图片] 缩放比例: {image_scale}")
    print(f"[处理图片] 像素偏移: {pixel_shift}")
    print("=" * 50)
    
    try:
        img = read_image_safe(image_path, mainImage=True, color_depth=color_depth, image_scale=image_scale)
        
        if img is None:
            raise ValueError(f"无法读取源图片: {image_path}")
        
        all_boxes = []
        total_res = len(tiles)
        
        for idx, (res, ts) in enumerate(sorted(tiles.items(), reverse=True)):
            elapsed = time.time() - start_time
            if elapsed > timeout_seconds:
                raise TimeoutError(f"处理超时 ({timeout_seconds}秒)")
            
            print(f"\n[处理分辨率] {res} ({idx + 1}/{total_res})")
            
            boxes = image_boxes(img, res, pixel_shift)
            print(f"  - 生成 {len(boxes)} 个图片块")
            
            if len(boxes) == 0:
                print(f"  [警告] 没有生成任何图片块，跳过此分辨率")
                continue
            
            modes = []
            for box_idx, box in enumerate(boxes):
                m = mode_color(box['img'])
                modes.append(m)
            
            most_similar_tiles_result = []
            for mode_freq in modes:
                mst = most_similar_tile(mode_freq, ts)
                most_similar_tiles_result.append(mst)

            for i, (min_dist, tile) in enumerate(most_similar_tiles_result):
                boxes[i]['min_dist'] = min_dist
                boxes[i]['tile'] = tile

            all_boxes += boxes
            print(f"  - 累计处理 {len(all_boxes)} 个图片块")

        print(f"\n[处理完成] 共生成 {len(all_boxes)} 个图片块")
        return all_boxes, img.shape
        
    except TimeoutError as e:
        print(f"[超时错误] {e}")
        raise
    except Exception as e:
        print(f"[异常] 处理图片时出错: {e}")
        traceback.print_exc()
        raise


def place_tile(img, box, overlap_tiles=False):
    try:
        p1 = np.flip(box['pos'])
        p2 = p1 + box['img'].shape[:2]
        img_box = img[p1[0]:p2[0], p1[1]:p2[1]]
        
        if box['tile'] is None:
            return
        
        if len(box['tile'].shape) >= 4 or box['tile'].shape[2] >= 4:
            mask = box['tile'][:, :, 3] != 0
        else:
            mask = np.ones(box['tile'].shape[:2], dtype=bool)
        
        mask = mask[:img_box.shape[0], :img_box.shape[1]]
        
        tile_to_place = box['tile'][:img_box.shape[0], :img_box.shape[1], :]
        
        if overlap_tiles or not np.any(img_box[mask]):
            if len(tile_to_place.shape) == 3 and tile_to_place.shape[2] == 3:
                tile_to_place = cv2.cvtColor(tile_to_place, cv2.COLOR_BGR2BGRA)
            img_box[mask] = tile_to_place[mask]
    except Exception as e:
        print(f"[警告] 放置瓦片时出错: {e}")


def create_tiled_image(boxes, res, overlap_tiles=False, timeout_seconds: int = 300) -> np.ndarray:
    start_time = time.time()
    
    print("\n" + "=" * 50)
    print("[生成图片] 开始生成马赛克图片...")
    print(f"[生成图片] 输出尺寸: {res}")
    print(f"[生成图片] 瓦片数量: {len(boxes)}")
    print(f"[生成图片] 允许重叠: {overlap_tiles}")
    print("=" * 50)
    
    try:
        img = np.zeros(shape=(res[0], res[1], 4), dtype=np.uint8)

        sorted_boxes = sorted(boxes, key=lambda x: x['min_dist'], reverse=overlap_tiles)
        total_boxes = len(sorted_boxes)
        
        for idx, box in enumerate(sorted_boxes):
            elapsed = time.time() - start_time
            if elapsed > timeout_seconds:
                raise TimeoutError(f"生成图片超时 ({timeout_seconds}秒)")
            
            if idx % 1000 == 0 and idx > 0:
                print(f"[进度] 放置瓦片 {idx}/{total_boxes}...")
            
            place_tile(img, box, overlap_tiles)

        print(f"\n[生成完成] 成功生成马赛克图片!")
        return img
        
    except TimeoutError as e:
        print(f"[超时错误] {e}")
        raise
    except Exception as e:
        print(f"[异常] 生成图片时出错: {e}")
        traceback.print_exc()
        raise


def find_tiles_folder(tiles_job_id: str) -> Optional[Path]:
    folders_to_check = []
    
    if "/" in tiles_job_id:
        parts = tiles_job_id.split("/")
        if len(parts) == 2:
            parent, child = parts
            folders_to_check.append(PROJECT_TILES_DIR / parent / child)
            folders_to_check.append(WEB_TILES_DIR / parent / child)
    
    folders_to_check.extend([
        WEB_TILES_DIR / tiles_job_id,
        WEB_TILES_DIR / f"gen_{tiles_job_id}",
        PROJECT_TILES_DIR / tiles_job_id,
        PROJECT_TILES_DIR / tiles_job_id / f"gen_{tiles_job_id}",
    ])
    
    print(f"\n[查找瓦片文件夹] 正在查找: {tiles_job_id}")
    
    for folder in folders_to_check:
        if folder.exists() and folder.is_dir():
            image_files = find_all_image_files_in_folder(str(folder))
            if len(image_files) > 0:
                print(f"  [找到] {folder} ({len(image_files)} 个图片)")
                return folder
            else:
                print(f"  [跳过] {folder} (没有图片文件)")
    
    print(f"  [未找到] 所有检查的路径都没有有效的图片")
    return None


def update_job_status(job_id: str, status: str, progress: int, message: str, extra: Dict = None):
    if job_id not in job_status:
        job_status[job_id] = {}
    
    job_status[job_id].update({
        "status": status,
        "progress": progress,
        "message": message
    })
    
    if extra:
        job_status[job_id].update(extra)
    
    print(f"[状态更新] {job_id}: {status} ({progress}%) - {message}")


def run_tiler_job(job_id: str, image_path: str, tiles_paths: List[str], config: TilerConfig, image_job_id: str = None, tiles_job_id: str = None):
    try:
        update_job_status(job_id, "running", 5, "正在加载瓦片...")

        tiles, loaded_count = load_tiles_safe(
            tiles_paths,
            color_depth=config.color_depth,
            resizing_scales=config.resizing_scales
        )

        if len(tiles) == 0 or loaded_count == 0:
            update_job_status(job_id, "failed", 0, "没有加载到任何有效的瓦片图片。请检查瓦片文件夹是否包含图片文件。")
            return

        update_job_status(
            job_id, 
            "running", 
            20, 
            f"已加载 {loaded_count} 个瓦片 ({len(tiles)} 种尺寸)，正在处理图片..."
        )

        pixel_shift = (config.pixel_shift_x, config.pixel_shift_y) if (config.pixel_shift_x and config.pixel_shift_y) else None

        boxes, original_res = get_processed_image_boxes_single_thread(
            image_path,
            tiles,
            color_depth=config.color_depth,
            image_scale=config.image_scale,
            pixel_shift=pixel_shift,
            timeout_seconds=600
        )

        if len(boxes) == 0:
            update_job_status(job_id, "failed", 0, "没有生成任何图片块。请检查参数配置或图片尺寸。")
            return

        update_job_status(
            job_id, 
            "running", 
            70, 
            f"正在生成马赛克图片 ({len(boxes)} 个瓦片)..."
        )

        img = create_tiled_image(
            boxes, 
            original_res, 
            overlap_tiles=config.overlap_tiles,
            timeout_seconds=600
        )

        output_path = OUTPUT_DIR / f"{job_id}.png"
        cv2.imwrite(str(output_path), img)

        tiles_folder = find_tiles_folder(tiles_job_id) if tiles_job_id else None
        
        thumbnail_path = OUTPUT_DIR / f"thumb_{job_id}.png"
        generate_thumbnail(str(output_path), str(thumbnail_path))
        
        config_dict = {
            "color_depth": config.color_depth,
            "image_scale": config.image_scale,
            "resizing_scales": config.resizing_scales,
            "pixel_shift_x": config.pixel_shift_x,
            "pixel_shift_y": config.pixel_shift_y,
            "overlap_tiles": config.overlap_tiles,
            "pool_size": config.pool_size
        }
        
        add_to_history({
            "job_id": job_id,
            "image_job_id": image_job_id,
            "tiles_job_id": tiles_job_id,
            "tiles_count": len(boxes),
            "config": config_dict,
            "output_path": str(output_path),
            "thumbnail_path": str(thumbnail_path),
            "image_path": image_path,
            "tiles_folder": str(tiles_folder) if tiles_folder else None,
            "created_at": datetime.now().isoformat()
        })

        update_job_status(
            job_id, 
            "completed", 
            100, 
            f"成功生成马赛克图片！共使用 {len(boxes)} 个瓦片。",
            {
                "output_path": str(output_path),
                "image_job_id": image_job_id,
                "tiles_job_id": tiles_job_id,
                "image_path": image_path,
                "tiles_folder": str(tiles_folder) if tiles_folder else None,
                "tiles_count": len(boxes),
                "created_at": datetime.now().isoformat(),
                "config": config_dict,
                "thumbnail_path": str(thumbnail_path)
            }
        )
        
    except TimeoutError as e:
        update_job_status(job_id, "failed", 0, f"处理超时: {str(e)}。请尝试减小图片尺寸或降低复杂度。")
    except Exception as e:
        error_msg = str(e)
        print(f"\n[严重错误] 任务执行失败: {job_id}")
        print(f"[错误详情] {error_msg}")
        traceback.print_exc()
        update_job_status(job_id, "failed", 0, f"处理出错: {error_msg}")


def run_gen_tiles_job(job_id: str, image_path: str, config: GenTilesConfig):
    try:
        update_job_status(job_id, "running", 5, "正在准备生成瓦片...")

        img_dir = os.path.dirname(image_path)
        img_name, ext = os.path.basename(image_path).rsplit('.', 1)
        out_folder = WEB_TILES_DIR / f"gen_{job_id}"
        out_folder.mkdir(parents=True, exist_ok=True)

        img = safe_cv2_imread(image_path, cv2.IMREAD_UNCHANGED)
        
        if img is None:
            update_job_status(job_id, "failed", 0, f"无法读取基础图片: {image_path}")
            return
            
        img = img.astype('float')

        if len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
        elif img.shape[2] == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)

        height, width, channels = img.shape
        center = (width / 2, height / 2)

        total_colors = (config.depth + 1) ** 3
        total_rotations = len(config.rotations)
        total = total_colors * total_rotations
        current = 0
        generated = 0

        print(f"\n[生成瓦片] 准备生成 {total} 个瓦片...")
        print(f"[生成瓦片] 基础图片尺寸: {width}x{height}")
        print(f"[生成瓦片] 颜色深度: {config.depth}")
        print(f"[生成瓦片] 旋转角度: {config.rotations}")

        for b in np.arange(0, 1.01, 1 / config.depth):
            for g in np.arange(0, 1.01, 1 / config.depth):
                for r in np.arange(0, 1.01, 1 / config.depth):
                    mult_vector = [b, g, r]
                    if channels >= 4:
                        mult_vector.append(1)
                    else:
                        while len(mult_vector) < channels:
                            mult_vector.append(1)
                    
                    mult_array = np.array(mult_vector)
                    new_img = img * mult_array
                    new_img = new_img.astype('uint8')
                    
                    for rotation in config.rotations:
                        try:
                            rotation_matrix = cv2.getRotationMatrix2D(center, rotation, 1)
                            abs_cos = abs(rotation_matrix[0, 0])
                            abs_sin = abs(rotation_matrix[0, 1])
                            new_w = int(height * abs_sin + width * abs_cos)
                            new_h = int(height * abs_cos + width * abs_sin)
                            rotation_matrix[0, 2] += new_w / 2 - center[0]
                            rotation_matrix[1, 2] += new_h / 2 - center[1]
                            
                            output_filename = f'{img_name}_{round(r, 1)}_{round(g, 1)}_{round(b, 1)}_r{rotation}.{ext}'
                            output_path = out_folder / output_filename
                            
                            cv2.imwrite(
                                str(output_path),
                                cv2.warpAffine(new_img, rotation_matrix, (new_w, new_h)),
                                [cv2.IMWRITE_PNG_COMPRESSION, 9]
                            )
                            generated += 1
                        except Exception as e:
                            print(f"[警告] 生成瓦片失败 (r={r}, g={g}, b={b}, rotation={rotation}): {e}")
                            continue
                            
                        current += 1
                        if current % 50 == 0 or current == total:
                            progress = int(current / total * 100)
                            update_job_status(
                                job_id, 
                                "running", 
                                progress, 
                                f"正在生成瓦片... {current}/{total}"
                            )

        if generated == 0:
            update_job_status(job_id, "failed", 0, "没有成功生成任何瓦片。请检查基础图片格式。")
            return

        update_job_status(
            job_id, 
            "completed", 
            100, 
            f"成功生成 {generated} 个瓦片！",
            {"tiles_folder": str(out_folder)}
        )
        
    except Exception as e:
        error_msg = str(e)
        print(f"\n[严重错误] 瓦片生成任务失败: {job_id}")
        print(f"[错误详情] {error_msg}")
        traceback.print_exc()
        update_job_status(job_id, "failed", 0, f"生成瓦片出错: {error_msg}")


@app.get("/", response_class=HTMLResponse)
async def root():
    html_path = Path(__file__).parent / "static" / "index.html"
    if html_path.exists():
        return FileResponse(str(html_path))
    return HTMLResponse(content="<h1>Tiler Web API</h1><p>Visit <a href='/docs'>/docs</a> for API documentation.</p>")


@app.post("/api/upload/image")
async def upload_image(file: UploadFile = File(...)):
    try:
        job_id = str(uuid.uuid4())
        ext = Path(file.filename).suffix.lower() or ".png"
        
        if ext not in SUPPORTED_IMAGE_EXTENSIONS:
            ext = '.png'
            
        file_path = UPLOAD_DIR / f"{job_id}{ext}"

        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        print(f"\n[上传图片] 成功上传: {file.filename}")
        print(f"  - 保存路径: {file_path}")
        print(f"  - Job ID: {job_id}")

        return {
            "success": True,
            "job_id": job_id, 
            "filename": file.filename, 
            "path": str(file_path)
        }
    except Exception as e:
        print(f"\n[上传错误] {e}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"上传失败: {str(e)}")


@app.post("/api/upload/tiles")
async def upload_tiles(files: List[UploadFile] = File(...)):
    try:
        job_id = str(uuid.uuid4())
        tiles_folder = WEB_TILES_DIR / job_id
        tiles_folder.mkdir(parents=True, exist_ok=True)

        uploaded_files = []
        skipped_files = []
        
        for file in files:
            ext = Path(file.filename).suffix.lower()
            if ext in SUPPORTED_IMAGE_EXTENSIONS:
                file_path = tiles_folder / file.filename
                with open(file_path, "wb") as buffer:
                    shutil.copyfileobj(file.file, buffer)
                uploaded_files.append(file.filename)
            else:
                skipped_files.append(file.filename)

        if len(uploaded_files) == 0:
            raise HTTPException(
                status_code=400, 
                detail=f"没有上传有效的图片文件。支持的格式: {', '.join(SUPPORTED_IMAGE_EXTENSIONS)}"
            )
        
        print(f"\n[上传瓦片] 成功上传 {len(uploaded_files)} 个文件")
        if skipped_files:
            print(f"  - 跳过 {len(skipped_files)} 个不支持的文件")
        print(f"  - 保存路径: {tiles_folder}")
        print(f"  - Job ID: {job_id}")

        return {
            "success": True,
            "job_id": job_id, 
            "tiles_folder": str(tiles_folder), 
            "uploaded_files": uploaded_files,
            "count": len(uploaded_files),
            "skipped": skipped_files
        }
    except HTTPException:
        raise
    except Exception as e:
        print(f"\n[上传错误] {e}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"上传失败: {str(e)}")


@app.post("/api/gen-tiles")
async def generate_tiles(
    background_tasks: BackgroundTasks,
    image_job_id: str = Form(...),
    depth: int = Form(4),
    rotations: str = Form("[0]")
):
    try:
        image_files = list(UPLOAD_DIR.glob(f"{image_job_id}.*"))
        if not image_files:
            raise HTTPException(status_code=404, detail=f"未找到上传的图片 (job_id: {image_job_id})")

        image_path = str(image_files[0])
        job_id = str(uuid.uuid4())

        try:
            import json
            rotations_list = json.loads(rotations)
            if not isinstance(rotations_list, list):
                rotations_list = [0]
        except:
            try:
                rotations_list = eval(rotations)
                if not isinstance(rotations_list, list):
                    rotations_list = [0]
            except:
                rotations_list = [0]

        config = GenTilesConfig(depth=depth, rotations=rotations_list)
        
        update_job_status(job_id, "running", 0, "任务已加入队列...")

        background_tasks.add_task(run_gen_tiles_job, job_id, image_path, config)
        
        print(f"\n[生成瓦片任务] 已创建任务: {job_id}")
        print(f"  - 基础图片: {image_path}")
        print(f"  - 颜色深度: {depth}")
        print(f"  - 旋转角度: {rotations_list}")

        return {
            "success": True,
            "job_id": job_id, 
            "status": "started",
            "message": "瓦片生成任务已开始"
        }
    except HTTPException:
        raise
    except Exception as e:
        print(f"\n[任务创建错误] {e}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"创建任务失败: {str(e)}")


@app.post("/api/tiler/run")
async def run_tiler(
    background_tasks: BackgroundTasks,
    image_job_id: str = Form(...),
    tiles_job_id: str = Form(...),
    color_depth: int = Form(32),
    image_scale: float = Form(1.0),
    resizing_scales: str = Form("[0.5, 0.4, 0.3, 0.2, 0.1]"),
    pixel_shift_x: int = Form(5),
    pixel_shift_y: int = Form(5),
    overlap_tiles: bool = Form(False),
    pool_size: int = Form(4)
):
    try:
        print(f"\n{'='*60}")
        print(f"[新请求] 开始处理马赛克生成请求")
        print(f"{'='*60}")
        print(f"  - 图片 Job ID: {image_job_id}")
        print(f"  - 瓦片 Job ID: {tiles_job_id}")
        print(f"  - 颜色深度: {color_depth}")
        print(f"  - 图片缩放: {image_scale}")
        print(f"  - 瓦片缩放: {resizing_scales}")
        print(f"  - 像素偏移: ({pixel_shift_x}, {pixel_shift_y})")
        print(f"  - 允许重叠: {overlap_tiles}")
        print(f"{'='*60}\n")

        image_files = list(UPLOAD_DIR.glob(f"{image_job_id}.*"))
        if not image_files:
            raise HTTPException(
                status_code=404, 
                detail=f"未找到源图片 (job_id: {image_job_id})。请确保已上传图片。"
            )

        tiles_folder = find_tiles_folder(tiles_job_id)
        
        if not tiles_folder:
            raise HTTPException(
                status_code=404, 
                detail=f"未找到瓦片文件夹 (job_id: {tiles_job_id})。\n"
                       f"请检查以下内容：\n"
                       f"1. 是否选择了有效的瓦片集合\n"
                       f"2. 瓦片文件夹是否包含图片文件\n"
                       f"3. 支持的图片格式: {', '.join(SUPPORTED_IMAGE_EXTENSIONS)}"
            )

        image_path = str(image_files[0])
        tiles_paths = [str(tiles_folder)]
        job_id = str(uuid.uuid4())

        try:
            import json
            scales_list = json.loads(resizing_scales)
            if not isinstance(scales_list, list):
                scales_list = [0.5, 0.4, 0.3, 0.2, 0.1]
        except:
            try:
                scales_list = eval(resizing_scales)
                if not isinstance(scales_list, list):
                    scales_list = [0.5, 0.4, 0.3, 0.2, 0.1]
            except:
                scales_list = [0.5, 0.4, 0.3, 0.2, 0.1]

        config = TilerConfig(
            color_depth=color_depth,
            image_scale=image_scale,
            resizing_scales=scales_list,
            pixel_shift_x=pixel_shift_x,
            pixel_shift_y=pixel_shift_y,
            overlap_tiles=overlap_tiles,
            pool_size=pool_size
        )

        update_job_status(job_id, "running", 0, "任务已加入队列...")

        background_tasks.add_task(run_tiler_job, job_id, image_path, tiles_paths, config, image_job_id, tiles_job_id)

        print(f"\n[任务创建成功] Job ID: {job_id}")
        print(f"  - 源图片: {image_path}")
        print(f"  - 瓦片文件夹: {tiles_folder}")

        return {
            "success": True,
            "job_id": job_id, 
            "status": "started",
            "message": "马赛克生成任务已开始",
            "image_path": image_path,
            "tiles_folder": str(tiles_folder)
        }
    except HTTPException:
        raise
    except Exception as e:
        print(f"\n[严重错误] 创建任务失败: {e}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"创建任务失败: {str(e)}")


@app.get("/api/status/{job_id}")
async def get_job_status(job_id: str):
    if not job_id or job_id.strip() == "" or job_id == "undefined" or job_id == "null":
        return JSONResponse(
            status_code=400,
            content={
                "success": False,
                "status": "invalid",
                "progress": 0,
                "message": "无效的任务ID"
            }
        )
        
    if job_id not in job_status:
        return JSONResponse(
            status_code=404,
            content={
                "success": False,
                "status": "not_found",
                "progress": 0,
                "message": f"任务 '{job_id}' 不存在或已过期。请刷新页面重试。"
            }
        )
        
    result = job_status[job_id].copy()
    result["success"] = True
    return result


@app.get("/api/output/{job_id}")
async def get_output(job_id: str):
    if not job_id or job_id.strip() == "" or job_id == "undefined" or job_id == "null":
        raise HTTPException(status_code=400, detail="无效的任务ID")
        
    output_path = OUTPUT_DIR / f"{job_id}.png"
    if not output_path.exists():
        raise HTTPException(status_code=404, detail=f"输出文件不存在 (job_id: {job_id})")
        
    return FileResponse(str(output_path), media_type="image/png")


@app.get("/api/tiles/list")
async def list_available_tiles():
    try:
        tiles_info = []
        
        print("\n[获取瓦片列表] 开始扫描可用的瓦片...")
        
        if PROJECT_TILES_DIR.exists():
            print(f"  [扫描] 项目内置瓦片目录: {PROJECT_TILES_DIR}")
            folders = find_tile_folders_in_directory(PROJECT_TILES_DIR)
            
            for folder in folders:
                display_name = folder["name"]
                if folder["is_subfolder"]:
                    display_name = f"📁 {display_name}"
                else:
                    display_name = f"🎨 {display_name}"
                
                tiles_info.append({
                    "name": folder["name"],
                    "display_name": display_name,
                    "path": folder["path"],
                    "type": "builtin",
                    "tile_count": folder["image_count"],
                    "is_subfolder": folder["is_subfolder"]
                })
        
        if WEB_TILES_DIR.exists():
            print(f"  [扫描] 用户上传瓦片目录: {WEB_TILES_DIR}")
            folders = find_tile_folders_in_directory(WEB_TILES_DIR)
            
            for folder in folders:
                folder_type = "generated" if folder["name"].startswith("gen_") or ("/gen_" in folder["name"]) else "uploaded"
                display_name = folder["name"]
                if folder_type == "generated":
                    display_name = f"✨ {display_name}"
                else:
                    display_name = f"📤 {display_name}"
                
                tiles_info.append({
                    "name": folder["name"],
                    "display_name": display_name,
                    "path": folder["path"],
                    "type": folder_type,
                    "tile_count": folder["image_count"],
                    "is_subfolder": folder["is_subfolder"]
                })
        
        print(f"  [完成] 共找到 {len(tiles_info)} 个瓦片集合")
        for info in tiles_info:
            print(f"    - {info['display_name']}: {info['tile_count']} 张图片")
        
        return {
            "success": True,
            "tiles": tiles_info,
            "count": len(tiles_info)
        }
    except Exception as e:
        print(f"\n[错误] 获取瓦片列表失败: {e}")
        traceback.print_exc()
        return {
            "success": False,
            "tiles": [],
            "count": 0,
            "error": str(e)
        }


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    print(f"\n{'!'*60}")
    print(f"[全局异常] 未捕获的异常")
    print(f"{'!'*60}")
    print(f"  - URL: {request.url}")
    print(f"  - 方法: {request.method}")
    print(f"  - 异常: {exc}")
    print(f"{'!'*60}\n")
    traceback.print_exc()
    
    return JSONResponse(
        status_code=500,
        content={
            "success": False,
            "error": str(exc),
            "detail": "服务器内部错误，请查看后台日志获取详细信息"
        }
    )


@app.get("/api/export/zip/{job_id}")
async def export_zip(job_id: str):
    if not job_id or job_id.strip() == "" or job_id == "undefined" or job_id == "null":
        raise HTTPException(status_code=400, detail="无效的任务ID")
    
    if job_id not in job_status:
        raise HTTPException(status_code=404, detail=f"任务 '{job_id}' 不存在或已过期")
    
    job_data = job_status[job_id]
    if job_data.get("status") != "completed":
        raise HTTPException(status_code=400, detail=f"任务尚未完成，当前状态: {job_data.get('status')}")
    
    zip_buffer = io.BytesIO()
    
    with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zip_file:
        output_path = job_data.get("output_path")
        if output_path and os.path.exists(output_path):
            zip_file.write(output_path, "mosaic_result.png")
        
        image_path = job_data.get("image_path")
        if image_path and os.path.exists(image_path):
            image_name = os.path.basename(image_path)
            zip_file.write(image_path, f"original_{image_name}")
        
        tiles_folder = job_data.get("tiles_folder")
        if tiles_folder and os.path.exists(tiles_folder):
            tile_files = find_all_image_files_in_folder(tiles_folder)
            for tile_file in tile_files:
                rel_path = os.path.relpath(tile_file, tiles_folder)
                arcname = os.path.join("tiles", rel_path)
                if os.path.exists(tile_file):
                    zip_file.write(tile_file, arcname)
        
        info_content = f"""Tiler 马赛克导出信息
========================
任务ID: {job_id}
创建时间: {job_data.get('created_at', '未知')}
使用瓦片数: {job_data.get('tiles_count', '未知')}
源图片ID: {job_data.get('image_job_id', '未知')}
瓦片ID: {job_data.get('tiles_job_id', '未知')}

文件说明:
- mosaic_result.png: 生成的马赛克图片
- original_*: 原始源图片
- tiles/: 使用的瓦片图片文件夹
"""
        zip_file.writestr("README.txt", info_content)
    
    zip_buffer.seek(0)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"tiler_export_{job_id[:8]}_{timestamp}.zip"
    
    return StreamingResponse(
        io.BytesIO(zip_buffer.getvalue()),
        media_type="application/zip",
        headers={
            "Content-Disposition": f"attachment; filename={filename}"
        }
    )


@app.get("/api/share/link/{job_id}")
async def get_share_link(job_id: str, request: Request):
    if not job_id or job_id.strip() == "" or job_id == "undefined" or job_id == "null":
        raise HTTPException(status_code=400, detail="无效的任务ID")
    
    if job_id not in job_status:
        raise HTTPException(status_code=404, detail=f"任务 '{job_id}' 不存在或已过期")
    
    job_data = job_status[job_id]
    if job_data.get("status") != "completed":
        raise HTTPException(status_code=400, detail=f"任务尚未完成，当前状态: {job_data.get('status')}")
    
    base_url = str(request.base_url).rstrip("/")
    image_url = f"{base_url}/api/output/{job_id}"
    export_url = f"{base_url}/api/export/zip/{job_id}"
    
    return {
        "success": True,
        "job_id": job_id,
        "image_url": image_url,
        "export_url": export_url,
        "created_at": job_data.get("created_at"),
        "tiles_count": job_data.get("tiles_count")
    }


@app.get("/api/share/card/{job_id}")
async def get_share_card(job_id: str, request: Request):
    if not job_id or job_id.strip() == "" or job_id == "undefined" or job_id == "null":
        raise HTTPException(status_code=400, detail="无效的任务ID")
    
    if job_id not in job_status:
        raise HTTPException(status_code=404, detail=f"任务 '{job_id}' 不存在或已过期")
    
    job_data = job_status[job_id]
    if job_data.get("status") != "completed":
        raise HTTPException(status_code=400, detail=f"任务尚未完成，当前状态: {job_data.get('status')}")
    
    base_url = str(request.base_url).rstrip("/")
    image_url = f"{base_url}/api/output/{job_id}"
    
    html_card = f"""
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <meta property="og:title" content="Tiler 马赛克图片" />
    <meta property="og:image" content="{image_url}" />
    <meta property="og:description" content="使用 Tiler 生成的马赛克图片，共使用 {job_data.get('tiles_count', 'N/A')} 个瓦片" />
    <title>Tiler 分享卡片</title>
    <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            display: flex;
            justify-content: center;
            align-items: center;
            padding: 20px;
        }}
        .card {{
            background: white;
            border-radius: 20px;
            padding: 30px;
            max-width: 600px;
            width: 100%;
            box-shadow: 0 20px 60px rgba(0,0,0,0.3);
            text-align: center;
        }}
        .card h1 {{
            color: #333;
            margin-bottom: 20px;
            font-size: 1.8em;
        }}
        .card img {{
            max-width: 100%;
            border-radius: 10px;
            box-shadow: 0 5px 20px rgba(0,0,0,0.1);
            margin-bottom: 20px;
        }}
        .info {{
            background: #f8f9ff;
            padding: 15px;
            border-radius: 10px;
            margin-bottom: 20px;
        }}
        .info p {{
            color: #666;
            margin: 5px 0;
        }}
        .btn {{
            display: inline-block;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 12px 30px;
            border-radius: 25px;
            text-decoration: none;
            font-weight: 600;
            transition: transform 0.2s ease, box-shadow 0.2s ease;
            margin: 5px;
        }}
        .btn:hover {{
            transform: translateY(-2px);
            box-shadow: 0 5px 20px rgba(102, 126, 234, 0.4);
        }}
        .btn-secondary {{
            background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        }}
    </style>
</head>
<body>
    <div class="card">
        <h1>🎨 Tiler 马赛克图片</h1>
        <img src="{image_url}" alt="马赛克图片">
        <div class="info">
            <p><strong>任务ID:</strong> {job_id}</p>
            <p><strong>创建时间:</strong> {job_data.get('created_at', '未知')}</p>
            <p><strong>使用瓦片数:</strong> {job_data.get('tiles_count', '未知')}</p>
        </div>
        <a href="{image_url}" class="btn" download>💾 下载图片</a>
        <a href="{base_url}/api/export/zip/{job_id}" class="btn btn-secondary">📦 下载完整包</a>
        <p style="margin-top: 20px; color: #999; font-size: 0.9em;">
            由 <a href="{base_url}" style="color: #667eea; text-decoration: none;">Tiler</a> 生成
        </p>
    </div>
</body>
</html>
"""
    return HTMLResponse(content=html_card)


static_dir = Path(__file__).parent / "static"
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


def load_history():
    global history_records
    try:
        if HISTORY_FILE.exists():
            with open(HISTORY_FILE, 'r', encoding='utf-8') as f:
                history_records = json.load(f)
    except Exception as e:
        print(f"[警告] 加载历史记录失败: {e}")
        history_records = []


def save_history():
    try:
        with open(HISTORY_FILE, 'w', encoding='utf-8') as f:
            json.dump(history_records[-MAX_HISTORY_ITEMS:], f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"[警告] 保存历史记录失败: {e}")


def add_to_history(job_data: Dict[str, Any]):
    global history_records
    record = {
        "id": job_data.get("job_id") or str(uuid.uuid4()),
        "image_job_id": job_data.get("image_job_id"),
        "tiles_job_id": job_data.get("tiles_job_id"),
        "tiles_count": job_data.get("tiles_count"),
        "config": job_data.get("config", {}),
        "output_path": job_data.get("output_path"),
        "image_path": job_data.get("image_path"),
        "tiles_folder": job_data.get("tiles_folder"),
        "created_at": job_data.get("created_at") or datetime.now().isoformat(),
        "thumbnail_path": job_data.get("thumbnail_path")
    }
    history_records.insert(0, record)
    if len(history_records) > MAX_HISTORY_ITEMS:
        history_records = history_records[:MAX_HISTORY_ITEMS]
    save_history()
    return record


def generate_thumbnail(image_path: str, thumbnail_path: str, max_size: int = 200):
    try:
        img = safe_cv2_imread(image_path)
        if img is None:
            return None
        h, w = img.shape[:2]
        scale = min(max_size / w, max_size / h)
        if scale < 1:
            img = cv2.resize(img, (int(w * scale), int(h * scale)))
        cv2.imwrite(str(thumbnail_path), img)
        return str(thumbnail_path)
    except Exception as e:
        print(f"[警告] 生成缩略图失败: {e}")
        return None


@app.get("/api/styles/list")
async def list_style_presets():
    try:
        presets_list = []
        for preset_id, preset_data in STYLE_PRESETS.items():
            presets_list.append({
                "id": preset_id,
                "name": preset_data["name"],
                "description": preset_data["description"],
                "icon": preset_data["icon"],
                "config": preset_data["config"]
            })
        return {
            "success": True,
            "presets": presets_list,
            "count": len(presets_list)
        }
    except Exception as e:
        print(f"[错误] 获取风格预设列表失败: {e}")
        traceback.print_exc()
        return {
            "success": False,
            "presets": [],
            "count": 0,
            "error": str(e)
        }


@app.get("/api/styles/{preset_id}")
async def get_style_preset(preset_id: str):
    try:
        if preset_id not in STYLE_PRESETS:
            raise HTTPException(status_code=404, detail=f"风格预设 '{preset_id}' 不存在")
        
        preset_data = STYLE_PRESETS[preset_id]
        return {
            "success": True,
            "id": preset_id,
            "name": preset_data["name"],
            "description": preset_data["description"],
            "icon": preset_data["icon"],
            "config": preset_data["config"]
        }
    except HTTPException:
        raise
    except Exception as e:
        print(f"[错误] 获取风格预设失败: {e}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"获取风格预设失败: {str(e)}")


class BatchImageUpload(BaseModel):
    image_job_ids: List[str]
    tiles_job_id: str
    style_preset: Optional[str] = None
    color_depth: Optional[int] = None
    image_scale: Optional[float] = None
    resizing_scales: Optional[List[float]] = None
    pixel_shift_x: Optional[int] = None
    pixel_shift_y: Optional[int] = None
    overlap_tiles: Optional[bool] = None
    pool_size: Optional[int] = None


@app.post("/api/batch/upload")
async def batch_upload_images(files: List[UploadFile] = File(...)):
    try:
        uploaded = []
        skipped = []
        
        for file in files:
            ext = Path(file.filename).suffix.lower()
            if ext not in SUPPORTED_IMAGE_EXTENSIONS:
                skipped.append(file.filename)
                continue
            
            job_id = str(uuid.uuid4())
            file_path = UPLOAD_DIR / f"{job_id}{ext}"
            
            with open(file_path, "wb") as buffer:
                shutil.copyfileobj(file.file, buffer)
            
            uploaded.append({
                "job_id": job_id,
                "filename": file.filename,
                "path": str(file_path)
            })
        
        print(f"\n[批量上传] 成功上传 {len(uploaded)} 个文件")
        if skipped:
            print(f"  - 跳过 {len(skipped)} 个不支持的文件")
        
        return {
            "success": True,
            "uploaded": uploaded,
            "skipped": skipped,
            "count": len(uploaded)
        }
    except Exception as e:
        print(f"[错误] 批量上传失败: {e}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"批量上传失败: {str(e)}")


@app.post("/api/batch/run")
async def run_batch_tiler(
    background_tasks: BackgroundTasks,
    image_job_ids: str = Form(...),
    tiles_job_id: str = Form(...),
    style_preset: Optional[str] = Form(None),
    color_depth: Optional[int] = Form(None),
    image_scale: Optional[float] = Form(None),
    resizing_scales: Optional[str] = Form(None),
    pixel_shift_x: Optional[int] = Form(None),
    pixel_shift_y: Optional[int] = Form(None),
    overlap_tiles: Optional[bool] = Form(None),
    pool_size: Optional[int] = Form(None)
):
    try:
        try:
            import ast
            ids_list = ast.literal_eval(image_job_ids)
            if not isinstance(ids_list, list):
                ids_list = [image_job_ids]
        except:
            ids_list = [image_job_ids]
        
        print(f"\n[批量处理] 开始创建批量任务，共 {len(ids_list)} 张图片")
        
        config_dict = {}
        if style_preset and style_preset in STYLE_PRESETS:
            config_dict = STYLE_PRESETS[style_preset]["config"].copy()
            print(f"  - 使用风格预设: {style_preset}")
        
        if color_depth is not None:
            config_dict["color_depth"] = color_depth
        if image_scale is not None:
            config_dict["image_scale"] = image_scale
        if resizing_scales:
            try:
                import json
                config_dict["resizing_scales"] = json.loads(resizing_scales)
            except:
                try:
                    config_dict["resizing_scales"] = eval(resizing_scales)
                except:
                    pass
        if pixel_shift_x is not None:
            config_dict["pixel_shift_x"] = pixel_shift_x
        if pixel_shift_y is not None:
            config_dict["pixel_shift_y"] = pixel_shift_y
        if overlap_tiles is not None:
            config_dict["overlap_tiles"] = overlap_tiles
        if pool_size is not None:
            config_dict["pool_size"] = pool_size
        
        tiles_folder = find_tiles_folder(tiles_job_id)
        if not tiles_folder:
            raise HTTPException(
                status_code=404, 
                detail=f"未找到瓦片文件夹: {tiles_job_id}"
            )
        
        batch_job_id = str(uuid.uuid4())
        batch_job_status[batch_job_id] = {
            "status": "running",
            "total": len(ids_list),
            "completed": 0,
            "failed": 0,
            "jobs": [],
            "started_at": datetime.now().isoformat()
        }
        
        background_tasks.add_task(
            run_batch_jobs,
            batch_job_id,
            ids_list,
            str(tiles_folder),
            config_dict
        )
        
        return {
            "success": True,
            "batch_job_id": batch_job_id,
            "total": len(ids_list),
            "message": f"批量处理任务已创建，共 {len(ids_list)} 张图片"
        }
    except HTTPException:
        raise
    except Exception as e:
        print(f"[错误] 创建批量任务失败: {e}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"创建批量任务失败: {str(e)}")


def run_batch_jobs(batch_job_id: str, image_job_ids: List[str], tiles_folder: str, config_dict: Dict):
    try:
        for idx, image_job_id in enumerate(image_job_ids):
            try:
                print(f"\n[批量处理] 处理第 {idx + 1}/{len(image_job_ids)} 张图片: {image_job_id}")
                
                image_files = list(UPLOAD_DIR.glob(f"{image_job_id}.*"))
                if not image_files:
                    print(f"  [警告] 未找到图片: {image_job_id}")
                    batch_job_status[batch_job_id]["failed"] += 1
                    batch_job_status[batch_job_id]["jobs"].append({
                        "image_job_id": image_job_id,
                        "status": "failed",
                        "error": "未找到图片文件"
                    })
                    continue
                
                image_path = str(image_files[0])
                job_id = str(uuid.uuid4())
                
                config = TilerConfig(
                    color_depth=config_dict.get("color_depth", 32),
                    image_scale=config_dict.get("image_scale", 1.0),
                    resizing_scales=config_dict.get("resizing_scales", [0.5, 0.4, 0.3, 0.2, 0.1]),
                    pixel_shift_x=config_dict.get("pixel_shift_x", 5),
                    pixel_shift_y=config_dict.get("pixel_shift_y", 5),
                    overlap_tiles=config_dict.get("overlap_tiles", False),
                    pool_size=config_dict.get("pool_size", 4)
                )
                
                update_job_status(job_id, "running", 5, "正在加载瓦片...")
                job_status[job_id]["config"] = config_dict
                
                tiles, loaded_count = load_tiles_safe(
                    [tiles_folder],
                    color_depth=config.color_depth,
                    resizing_scales=config.resizing_scales
                )
                
                if len(tiles) == 0 or loaded_count == 0:
                    update_job_status(job_id, "failed", 0, "没有加载到任何有效的瓦片图片")
                    batch_job_status[batch_job_id]["failed"] += 1
                    batch_job_status[batch_job_id]["jobs"].append({
                        "job_id": job_id,
                        "image_job_id": image_job_id,
                        "status": "failed",
                        "error": "没有加载到有效的瓦片"
                    })
                    continue
                
                update_job_status(job_id, "running", 20, f"已加载 {loaded_count} 个瓦片，正在处理图片...")
                
                pixel_shift = (config.pixel_shift_x, config.pixel_shift_y) if (config.pixel_shift_x and config.pixel_shift_y) else None
                
                boxes, original_res = get_processed_image_boxes_single_thread(
                    image_path,
                    tiles,
                    color_depth=config.color_depth,
                    image_scale=config.image_scale,
                    pixel_shift=pixel_shift,
                    timeout_seconds=600
                )
                
                if len(boxes) == 0:
                    update_job_status(job_id, "failed", 0, "没有生成任何图片块")
                    batch_job_status[batch_job_id]["failed"] += 1
                    batch_job_status[batch_job_id]["jobs"].append({
                        "job_id": job_id,
                        "image_job_id": image_job_id,
                        "status": "failed",
                        "error": "没有生成任何图片块"
                    })
                    continue
                
                update_job_status(job_id, "running", 70, f"正在生成马赛克图片 ({len(boxes)} 个瓦片)...")
                
                img = create_tiled_image(
                    boxes,
                    original_res,
                    overlap_tiles=config.overlap_tiles,
                    timeout_seconds=600
                )
                
                output_path = OUTPUT_DIR / f"{job_id}.png"
                cv2.imwrite(str(output_path), img)
                
                thumbnail_path = OUTPUT_DIR / f"thumb_{job_id}.png"
                generate_thumbnail(str(output_path), str(thumbnail_path))
                
                update_job_status(
                    job_id,
                    "completed",
                    100,
                    f"成功生成马赛克图片！共使用 {len(boxes)} 个瓦片。",
                    {
                        "output_path": str(output_path),
                        "thumbnail_path": str(thumbnail_path),
                        "image_job_id": image_job_id,
                        "tiles_job_id": None,
                        "image_path": image_path,
                        "tiles_folder": tiles_folder,
                        "tiles_count": len(boxes),
                        "created_at": datetime.now().isoformat(),
                        "config": config_dict
                    }
                )
                
                add_to_history({
                    "job_id": job_id,
                    "image_job_id": image_job_id,
                    "tiles_count": len(boxes),
                    "config": config_dict,
                    "output_path": str(output_path),
                    "thumbnail_path": str(thumbnail_path),
                    "image_path": image_path,
                    "tiles_folder": tiles_folder,
                    "created_at": datetime.now().isoformat()
                })
                
                batch_job_status[batch_job_id]["completed"] += 1
                batch_job_status[batch_job_id]["jobs"].append({
                    "job_id": job_id,
                    "image_job_id": image_job_id,
                    "status": "completed",
                    "tiles_count": len(boxes),
                    "output_path": str(output_path)
                })
                
            except Exception as e:
                print(f"[错误] 处理图片 {image_job_id} 失败: {e}")
                traceback.print_exc()
                batch_job_status[batch_job_id]["failed"] += 1
                batch_job_status[batch_job_id]["jobs"].append({
                    "image_job_id": image_job_id,
                    "status": "failed",
                    "error": str(e)
                })
        
        batch_job_status[batch_job_id]["status"] = "completed"
        batch_job_status[batch_job_id]["completed_at"] = datetime.now().isoformat()
        print(f"\n[批量处理] 批量任务完成: {batch_job_id}")
        
    except Exception as e:
        print(f"[严重错误] 批量处理任务失败: {e}")
        traceback.print_exc()
        batch_job_status[batch_job_id]["status"] = "failed"
        batch_job_status[batch_job_id]["error"] = str(e)


@app.get("/api/batch/status/{batch_job_id}")
async def get_batch_job_status(batch_job_id: str):
    try:
        if not batch_job_id or batch_job_id.strip() == "" or batch_job_id == "undefined":
            raise HTTPException(status_code=400, detail="无效的批量任务ID")
        
        if batch_job_id not in batch_job_status:
            raise HTTPException(status_code=404, detail=f"批量任务 '{batch_job_id}' 不存在或已过期")
        
        result = batch_job_status[batch_job_id].copy()
        result["success"] = True
        return result
    except HTTPException:
        raise
    except Exception as e:
        print(f"[错误] 获取批量任务状态失败: {e}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"获取批量任务状态失败: {str(e)}")


@app.get("/api/preview/generate")
async def generate_preview(
    image_job_id: str,
    tiles_job_id: str,
    style_preset: Optional[str] = None,
    color_depth: Optional[int] = None,
    image_scale: Optional[float] = None,
    resizing_scales: Optional[str] = None,
    pixel_shift_x: Optional[int] = None,
    pixel_shift_y: Optional[int] = None,
    overlap_tiles: Optional[bool] = None,
    pool_size: Optional[int] = None
):
    try:
        print(f"\n[生成预览] 开始生成预览图")
        
        config_dict = {}
        if style_preset and style_preset in STYLE_PRESETS:
            config_dict = STYLE_PRESETS[style_preset]["config"].copy()
        
        if color_depth is not None:
            config_dict["color_depth"] = color_depth
        if image_scale is not None:
            config_dict["image_scale"] = image_scale
        if resizing_scales:
            try:
                import json
                config_dict["resizing_scales"] = json.loads(resizing_scales)
            except:
                pass
        if pixel_shift_x is not None:
            config_dict["pixel_shift_x"] = pixel_shift_x
        if pixel_shift_y is not None:
            config_dict["pixel_shift_y"] = pixel_shift_y
        if overlap_tiles is not None:
            config_dict["overlap_tiles"] = overlap_tiles
        
        config = TilerConfig(
            color_depth=config_dict.get("color_depth", 16),
            image_scale=min(config_dict.get("image_scale", 0.5), 0.5),
            resizing_scales=config_dict.get("resizing_scales", [0.3, 0.2]),
            pixel_shift_x=max(config_dict.get("pixel_shift_x", 15), 15),
            pixel_shift_y=max(config_dict.get("pixel_shift_y", 15), 15),
            overlap_tiles=config_dict.get("overlap_tiles", False),
            pool_size=config_dict.get("pool_size", 4)
        )
        
        image_files = list(UPLOAD_DIR.glob(f"{image_job_id}.*"))
        if not image_files:
            raise HTTPException(status_code=404, detail=f"未找到源图片: {image_job_id}")
        
        tiles_folder = find_tiles_folder(tiles_job_id)
        if not tiles_folder:
            raise HTTPException(status_code=404, detail=f"未找到瓦片文件夹: {tiles_job_id}")
        
        image_path = str(image_files[0])
        
        tiles, loaded_count = load_tiles_safe(
            [str(tiles_folder)],
            color_depth=config.color_depth,
            resizing_scales=config.resizing_scales
        )
        
        if len(tiles) == 0 or loaded_count == 0:
            raise HTTPException(status_code=400, detail="没有加载到任何有效的瓦片图片")
        
        pixel_shift = (config.pixel_shift_x, config.pixel_shift_y) if (config.pixel_shift_x and config.pixel_shift_y) else None
        
        boxes, original_res = get_processed_image_boxes_single_thread(
            image_path,
            tiles,
            color_depth=config.color_depth,
            image_scale=config.image_scale,
            pixel_shift=pixel_shift,
            timeout_seconds=120
        )
        
        if len(boxes) == 0:
            raise HTTPException(status_code=400, detail="没有生成任何图片块")
        
        img = create_tiled_image(
            boxes,
            original_res,
            overlap_tiles=config.overlap_tiles,
            timeout_seconds=120
        )
        
        preview_id = str(uuid.uuid4())
        preview_path = OUTPUT_DIR / f"preview_{preview_id}.png"
        cv2.imwrite(str(preview_path), img)
        
        return {
            "success": True,
            "preview_id": preview_id,
            "tiles_count": len(boxes),
            "output_size": original_res,
            "preview_url": f"/api/output/preview_{preview_id}"
        }
        
    except HTTPException:
        raise
    except Exception as e:
        print(f"[错误] 生成预览失败: {e}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"生成预览失败: {str(e)}")


@app.get("/api/history/list")
async def list_history(limit: int = 20):
    try:
        load_history()
        limited = history_records[:min(limit, len(history_records))]
        return {
            "success": True,
            "history": limited,
            "count": len(limited),
            "total": len(history_records)
        }
    except Exception as e:
        print(f"[错误] 获取历史记录失败: {e}")
        traceback.print_exc()
        return {
            "success": False,
            "history": [],
            "count": 0,
            "total": 0,
            "error": str(e)
        }


@app.get("/api/history/{job_id}")
async def get_history_item(job_id: str):
    try:
        load_history()
        for record in history_records:
            if record.get("id") == job_id:
                return {
                    "success": True,
                    "record": record
                }
        raise HTTPException(status_code=404, detail=f"历史记录 '{job_id}' 不存在")
    except HTTPException:
        raise
    except Exception as e:
        print(f"[错误] 获取历史记录失败: {e}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"获取历史记录失败: {str(e)}")


@app.delete("/api/history/{job_id}")
async def delete_history_item(job_id: str):
    try:
        load_history()
        global history_records
        original_length = len(history_records)
        history_records = [r for r in history_records if r.get("id") != job_id]
        save_history()
        
        if len(history_records) < original_length:
            return {
                "success": True,
                "message": f"已删除历史记录: {job_id}"
            }
        else:
            raise HTTPException(status_code=404, detail=f"历史记录 '{job_id}' 不存在")
    except HTTPException:
        raise
    except Exception as e:
        print(f"[错误] 删除历史记录失败: {e}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"删除历史记录失败: {str(e)}")


@app.delete("/api/history")
async def clear_all_history():
    try:
        global history_records
        history_records = []
        save_history()
        return {
            "success": True,
            "message": "已清空所有历史记录"
        }
    except Exception as e:
        print(f"[错误] 清空历史记录失败: {e}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"清空历史记录失败: {str(e)}")


@app.post("/api/history/{job_id}/restore")
async def restore_history_config(job_id: str):
    try:
        load_history()
        for record in history_records:
            if record.get("id") == job_id:
                return {
                    "success": True,
                    "config": record.get("config", {}),
                    "image_job_id": record.get("image_job_id"),
                    "tiles_job_id": record.get("tiles_job_id"),
                    "output_path": record.get("output_path"),
                    "thumbnail_path": record.get("thumbnail_path")
                }
        raise HTTPException(status_code=404, detail=f"历史记录 '{job_id}' 不存在")
    except HTTPException:
        raise
    except Exception as e:
        print(f"[错误] 恢复历史记录失败: {e}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"恢复历史记录失败: {str(e)}")


@app.get("/api/original/{job_id}")
async def get_original_image(job_id: str):
    try:
        if not job_id or job_id.strip() == "" or job_id == "undefined":
            raise HTTPException(status_code=400, detail="无效的任务ID")
        
        image_files = list(UPLOAD_DIR.glob(f"{job_id}.*"))
        if not image_files:
            load_history()
            for record in history_records:
                if record.get("id") == job_id and record.get("image_path"):
                    image_path = Path(record["image_path"])
                    if image_path.exists():
                        return FileResponse(str(image_path), media_type="image/png")
            
            raise HTTPException(status_code=404, detail=f"原始图片不存在 (job_id: {job_id})")
        
        return FileResponse(str(image_files[0]), media_type="image/png")
    except HTTPException:
        raise
    except Exception as e:
        print(f"[错误] 获取原始图片失败: {e}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"获取原始图片失败: {str(e)}")


import json

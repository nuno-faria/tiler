import os
import sys
import uuid
import shutil
import traceback
from pathlib import Path
from typing import Optional, List, Tuple
from concurrent.futures import ThreadPoolExecutor
import asyncio
import functools

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, BackgroundTasks, Request
from fastapi.responses import FileResponse, JSONResponse, HTMLResponse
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

job_status = {}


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


def color_quantization(img, n_colors):
    return np.round(img / 255 * n_colors) / n_colors * 255


def read_image(path, mainImage=False, color_depth=32, image_scale=1.0):
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"无法读取图片: {path}")
    if len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
    elif img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
    img = color_quantization(img.astype('float'), color_depth)
    if mainImage:
        img = cv2.resize(img, (0, 0), fx=image_scale, fy=image_scale)
    return img.astype('uint8')


def resize_image(img, ratio):
    if ratio <= 0:
        return img
    new_width = max(1, int(img.shape[1] * ratio))
    new_height = max(1, int(img.shape[0] * ratio))
    img = cv2.resize(img, (new_width, new_height))
    return img


def mode_color(img, ignore_alpha=False):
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


def load_tiles(paths, color_depth=32, resizing_scales=[0.5, 0.4, 0.3, 0.2, 0.1]):
    tiles = defaultdict(list)
    loaded_count = 0

    for path in paths:
        if os.path.isdir(path):
            for tile_name in os.listdir(path):
                tile_path = os.path.join(path, tile_name)
                try:
                    tile = read_image(tile_path, color_depth=color_depth)
                    mode, rel_freq = mode_color(tile, ignore_alpha=True)
                    if mode is not None and rel_freq is not None:
                        for scale in resizing_scales:
                            t = resize_image(tile, scale)
                            res = tuple(t.shape[:2])
                            tiles[res].append({
                                'tile': t,
                                'mode': mode,
                                'rel_freq': rel_freq
                            })
                        loaded_count += 1
                except Exception as e:
                    print(f"跳过瓦片 {tile_name}: {e}")
                    continue

    print(f"成功加载 {loaded_count} 个瓦片")
    return tiles


def image_boxes(img, res, pixel_shift):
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


def color_distance(c1, c2):
    c1_int = [int(x) for x in c1]
    c2_int = [int(x) for x in c2]
    return math.sqrt((c1_int[0] - c2_int[0]) ** 2 + (c1_int[1] - c2_int[1]) ** 2 + (c1_int[2] - c2_int[2]) ** 2)


def most_similar_tile(box_mode_freq, tiles):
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


def get_processed_image_boxes_single_thread(image_path, tiles, color_depth=32, image_scale=1.0, pixel_shift=(5, 5)):
    print("单线程模式处理图片...")
    img = read_image(image_path, mainImage=True, color_depth=color_depth, image_scale=image_scale)
    all_boxes = []

    total_res = len(tiles)
    for idx, (res, ts) in enumerate(sorted(tiles.items(), reverse=True)):
        print(f"处理分辨率 {res} ({idx + 1}/{total_res})...")
        boxes = image_boxes(img, res, pixel_shift)
        
        modes = []
        for box in boxes:
            m = mode_color(box['img'])
            modes.append(m)
        
        most_similar_tiles = []
        for mode_freq in modes:
            mst = most_similar_tile(mode_freq, ts)
            most_similar_tiles.append(mst)

        i = 0
        for min_dist, tile in most_similar_tiles:
            boxes[i]['min_dist'] = min_dist
            boxes[i]['tile'] = tile
            i += 1

        all_boxes += boxes

    return all_boxes, img.shape


def place_tile(img, box, overlap_tiles=False):
    p1 = np.flip(box['pos'])
    p2 = p1 + box['img'].shape[:2]
    img_box = img[p1[0]:p2[0], p1[1]:p2[1]]
    
    if box['tile'].shape[2] >= 4:
        mask = box['tile'][:, :, 3] != 0
    else:
        mask = np.ones(box['tile'].shape[:2], dtype=bool)
    
    mask = mask[:img_box.shape[0], :img_box.shape[1]]
    
    tile_to_place = box['tile'][:img_box.shape[0], :img_box.shape[1], :]
    
    if overlap_tiles or not np.any(img_box[mask]):
        if tile_to_place.shape[2] == 3:
            tile_to_place = cv2.cvtColor(tile_to_place, cv2.COLOR_BGR2BGRA)
        img_box[mask] = tile_to_place[mask]


def create_tiled_image(boxes, res, overlap_tiles=False):
    img = np.zeros(shape=(res[0], res[1], 4), dtype=np.uint8)

    sorted_boxes = sorted(boxes, key=lambda x: x['min_dist'], reverse=overlap_tiles)
    total_boxes = len(sorted_boxes)
    
    for idx, box in enumerate(sorted_boxes):
        if idx % 1000 == 0:
            print(f"放置瓦片 {idx}/{total_boxes}...")
        place_tile(img, box, overlap_tiles)

    return img


def find_tiles_folder(tiles_job_id: str) -> Optional[Path]:
    folders_to_check = [
        WEB_TILES_DIR / tiles_job_id,
        WEB_TILES_DIR / f"gen_{tiles_job_id}",
        PROJECT_TILES_DIR / tiles_job_id,
    ]
    
    for folder in folders_to_check:
        if folder.exists() and folder.is_dir():
            png_count = len(list(folder.glob("*.png")))
            jpg_count = len(list(folder.glob("*.jpg")))
            if png_count + jpg_count > 0:
                print(f"找到瓦片文件夹: {folder} ({png_count + jpg_count} 个文件)")
                return folder
    
    return None


def run_tiler_job(job_id: str, image_path: str, tiles_paths: List[str], config: TilerConfig):
    try:
        print(f"开始任务 {job_id}...")
        job_status[job_id] = {
            "status": "running", 
            "progress": 5, 
            "message": "正在加载瓦片..."
        }

        tiles = load_tiles(
            tiles_paths,
            color_depth=config.color_depth,
            resizing_scales=config.resizing_scales
        )

        if len(tiles) == 0:
            job_status[job_id] = {
                "status": "failed", 
                "progress": 0, 
                "message": "没有加载到任何有效的瓦片图片，请检查瓦片文件夹"
            }
            return

        job_status[job_id] = {
            "status": "running", 
            "progress": 20, 
            "message": f"已加载 {len(tiles)} 种瓦片尺寸，正在处理图片..."
        }

        pixel_shift = (config.pixel_shift_x, config.pixel_shift_y) if (config.pixel_shift_x and config.pixel_shift_y) else None

        boxes, original_res = get_processed_image_boxes_single_thread(
            image_path,
            tiles,
            color_depth=config.color_depth,
            image_scale=config.image_scale,
            pixel_shift=pixel_shift
        )

        if len(boxes) == 0:
            job_status[job_id] = {
                "status": "failed", 
                "progress": 0, 
                "message": "没有生成任何图片块，请检查参数配置"
            }
            return

        job_status[job_id] = {
            "status": "running", 
            "progress": 70, 
            "message": f"正在生成马赛克图片 ({len(boxes)} 个瓦片)..."
        }

        img = create_tiled_image(boxes, original_res, overlap_tiles=config.overlap_tiles)

        output_path = OUTPUT_DIR / f"{job_id}.png"
        cv2.imwrite(str(output_path), img)

        job_status[job_id] = {
            "status": "completed", 
            "progress": 100, 
            "message": "马赛克图片生成成功！",
            "output_path": str(output_path)
        }
        print(f"任务 {job_id} 完成，输出: {output_path}")
        
    except Exception as e:
        error_msg = str(e)
        traceback.print_exc()
        job_status[job_id] = {
            "status": "failed", 
            "progress": 0, 
            "message": f"处理出错: {error_msg}"
        }


def run_gen_tiles_job(job_id: str, image_path: str, config: GenTilesConfig):
    try:
        job_status[job_id] = {
            "status": "running", 
            "progress": 0, 
            "message": "正在准备生成瓦片..."
        }

        img_dir = os.path.dirname(image_path)
        img_name, ext = os.path.basename(image_path).rsplit('.', 1)
        out_folder = WEB_TILES_DIR / f"gen_{job_id}"
        out_folder.mkdir(parents=True, exist_ok=True)

        img = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
        if img is None:
            raise ValueError(f"无法读取图片: {image_path}")
            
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

        print(f"生成 {total} 个瓦片...")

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
                        except Exception as e:
                            print(f"生成瓦片失败: {e}")
                            continue
                            
                        current += 1
                        if current % 20 == 0 or current == total:
                            progress = int(current / total * 100)
                            job_status[job_id] = {
                                "status": "running",
                                "progress": progress,
                                "message": f"正在生成瓦片... {current}/{total}"
                            }

        generated_count = len(list(out_folder.glob("*.png"))) + len(list(out_folder.glob("*.jpg")))
        
        if generated_count == 0:
            job_status[job_id] = {
                "status": "failed",
                "progress": 0,
                "message": "没有成功生成任何瓦片"
            }
            return

        job_status[job_id] = {
            "status": "completed",
            "progress": 100,
            "message": f"成功生成 {generated_count} 个瓦片！",
            "tiles_folder": str(out_folder)
        }
        print(f"瓦片生成完成: {out_folder}")
        
    except Exception as e:
        error_msg = str(e)
        traceback.print_exc()
        job_status[job_id] = {
            "status": "failed", 
            "progress": 0, 
            "message": f"生成瓦片出错: {error_msg}"
        }


@app.get("/", response_class=HTMLResponse)
async def root():
    html_path = Path(__file__).parent / "static" / "index.html"
    if html_path.exists():
        return FileResponse(str(html_path))
    return HTMLResponse(content="<h1>Tiler Web API</h1><p>Visit <a href='/docs'>/docs</a> for API documentation.</p>")


@app.post("/api/upload/image")
async def upload_image(file: UploadFile = File(...)):
    job_id = str(uuid.uuid4())
    ext = Path(file.filename).suffix.lower() or ".png"
    
    if ext not in ['.png', '.jpg', '.jpeg', '.bmp']:
        ext = '.png'
        
    file_path = UPLOAD_DIR / f"{job_id}{ext}"

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    
    print(f"图片已上传: {file_path}")

    return {
        "success": True,
        "job_id": job_id, 
        "filename": file.filename, 
        "path": str(file_path)
    }


@app.post("/api/upload/tiles")
async def upload_tiles(files: List[UploadFile] = File(...)):
    job_id = str(uuid.uuid4())
    tiles_folder = WEB_TILES_DIR / job_id
    tiles_folder.mkdir(parents=True, exist_ok=True)

    uploaded_files = []
    for file in files:
        ext = Path(file.filename).suffix.lower()
        if ext in ['.png', '.jpg', '.jpeg', '.bmp']:
            file_path = tiles_folder / file.filename
            with open(file_path, "wb") as buffer:
                shutil.copyfileobj(file.file, buffer)
            uploaded_files.append(file.filename)

    if len(uploaded_files) == 0:
        raise HTTPException(status_code=400, detail="没有上传有效的图片文件")

    print(f"瓦片已上传: {tiles_folder} ({len(uploaded_files)} 个文件)")

    return {
        "success": True,
        "job_id": job_id, 
        "tiles_folder": str(tiles_folder), 
        "uploaded_files": uploaded_files,
        "count": len(uploaded_files)
    }


@app.post("/api/gen-tiles")
async def generate_tiles(
    background_tasks: BackgroundTasks,
    image_job_id: str = Form(...),
    depth: int = Form(4),
    rotations: str = Form("[0]")
):
    image_files = list(UPLOAD_DIR.glob(f"{image_job_id}.*"))
    if not image_files:
        raise HTTPException(status_code=404, detail="未找到上传的图片")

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
    
    job_status[job_id] = {
        "status": "running", 
        "progress": 0, 
        "message": "任务已加入队列..."
    }

    background_tasks.add_task(run_gen_tiles_job, job_id, image_path, config)

    return {
        "success": True,
        "job_id": job_id, 
        "status": "started",
        "message": "瓦片生成任务已开始"
    }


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
    print(f"收到请求: image_job_id={image_job_id}, tiles_job_id={tiles_job_id}")
    
    image_files = list(UPLOAD_DIR.glob(f"{image_job_id}.*"))
    if not image_files:
        raise HTTPException(status_code=404, detail=f"未找到源图片 (job_id: {image_job_id})")

    tiles_folder = find_tiles_folder(tiles_job_id)
    
    if not tiles_folder:
        raise HTTPException(
            status_code=404, 
            detail=f"未找到瓦片文件夹 (job_id: {tiles_job_id})。请确保已选择或上传瓦片。"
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

    job_status[job_id] = {
        "status": "running", 
        "progress": 0, 
        "message": "任务已加入队列..."
    }

    background_tasks.add_task(run_tiler_job, job_id, image_path, tiles_paths, config)

    print(f"任务已创建: {job_id}")

    return {
        "success": True,
        "job_id": job_id, 
        "status": "started",
        "message": "马赛克生成任务已开始"
    }


@app.get("/api/status/{job_id}")
async def get_job_status(job_id: str):
    if not job_id or job_id == "undefined":
        raise HTTPException(status_code=400, detail="无效的任务ID")
        
    if job_id not in job_status:
        return JSONResponse(
            status_code=404,
            content={
                "status": "not_found",
                "progress": 0,
                "message": f"任务 {job_id} 不存在或已过期"
            }
        )
        
    return job_status[job_id]


@app.get("/api/output/{job_id}")
async def get_output(job_id: str):
    if not job_id or job_id == "undefined":
        raise HTTPException(status_code=400, detail="无效的任务ID")
        
    output_path = OUTPUT_DIR / f"{job_id}.png"
    if not output_path.exists():
        raise HTTPException(status_code=404, detail="输出文件不存在")
        
    return FileResponse(str(output_path), media_type="image/png")


@app.get("/api/tiles/list")
async def list_available_tiles():
    tiles_info = []
    
    if PROJECT_TILES_DIR.exists():
        for item in PROJECT_TILES_DIR.iterdir():
            if item.is_dir():
                tile_count = len(list(item.glob("*.png"))) + len(list(item.glob("*.jpg")))
                if tile_count > 0:
                    tiles_info.append({
                        "name": item.name,
                        "path": str(item),
                        "type": "builtin",
                        "tile_count": tile_count
                    })
    
    if WEB_TILES_DIR.exists():
        for item in WEB_TILES_DIR.iterdir():
            if item.is_dir():
                tile_count = len(list(item.glob("*.png"))) + len(list(item.glob("*.jpg")))
                if tile_count > 0:
                    tiles_info.append({
                        "name": item.name,
                        "path": str(item),
                        "type": "generated" if item.name.startswith("gen_") else "uploaded",
                        "tile_count": tile_count
                    })
    
    print(f"返回 {len(tiles_info)} 个瓦片集合")
    
    return {
        "success": True,
        "tiles": tiles_info
    }


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    traceback.print_exc()
    return JSONResponse(
        status_code=500,
        content={
            "success": False,
            "error": str(exc),
            "detail": "服务器内部错误，请检查日志"
        }
    )


static_dir = Path(__file__).parent / "static"
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

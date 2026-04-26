import os
import sys
import uuid
import shutil
from pathlib import Path
from typing import Optional, List, Tuple
from concurrent.futures import ThreadPoolExecutor
import asyncio

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, BackgroundTasks
from fastapi.responses import FileResponse, JSONResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).parent.parent))

import conf
import cv2
import numpy as np
from collections import defaultdict
from multiprocessing import Pool
import math
import pickle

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
TILES_DIR = Path(__file__).parent / "tiles"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
TILES_DIR.mkdir(parents=True, exist_ok=True)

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
    if img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
    img = color_quantization(img.astype('float'), color_depth)
    if mainImage:
        img = cv2.resize(img, (0, 0), fx=image_scale, fy=image_scale)
    return img.astype('uint8')


def resize_image(img, ratio):
    img = cv2.resize(img, (int(img.shape[1] * ratio), int(img.shape[0] * ratio)))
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

    for path in paths:
        if os.path.isdir(path):
            for tile_name in os.listdir(path):
                tile_path = os.path.join(path, tile_name)
                try:
                    tile = read_image(tile_path, color_depth=color_depth)
                    mode, rel_freq = mode_color(tile, ignore_alpha=True)
                    if mode is not None:
                        for scale in resizing_scales:
                            t = resize_image(tile, scale)
                            res = tuple(t.shape[:2])
                            tiles[res].append({
                                'tile': t,
                                'mode': mode,
                                'rel_freq': rel_freq
                            })
                except Exception as e:
                    continue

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


def get_processed_image_boxes(image_path, tiles, color_depth=32, image_scale=1.0, pixel_shift=(5, 5), pool_size=4):
    img = read_image(image_path, mainImage=True, color_depth=color_depth, image_scale=image_scale)
    pool = Pool(pool_size)
    all_boxes = []

    for res, ts in sorted(tiles.items(), reverse=True):
        boxes = image_boxes(img, res, pixel_shift)
        modes = pool.map(mode_color, [x['img'] for x in boxes])
        most_similar_tiles = pool.starmap(most_similar_tile, zip(modes, [ts for x in range(len(modes))]))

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
    mask = box['tile'][:, :, 3] != 0
    mask = mask[:img_box.shape[0], :img_box.shape[1]]
    if overlap_tiles or not np.any(img_box[mask]):
        img_box[mask] = box['tile'][:img_box.shape[0], :img_box.shape[1], :][mask]


def create_tiled_image(boxes, res, overlap_tiles=False):
    img = np.zeros(shape=(res[0], res[1], 4), dtype=np.uint8)

    for box in sorted(boxes, key=lambda x: x['min_dist'], reverse=overlap_tiles):
        place_tile(img, box, overlap_tiles)

    return img


def run_tiler_job(job_id: str, image_path: str, tiles_paths: List[str], config: TilerConfig):
    try:
        job_status[job_id] = {"status": "running", "progress": 0, "message": "Loading tiles..."}

        tiles = load_tiles(
            tiles_paths,
            color_depth=config.color_depth,
            resizing_scales=config.resizing_scales
        )

        job_status[job_id] = {"status": "running", "progress": 30, "message": "Processing image boxes..."}

        pixel_shift = (config.pixel_shift_x, config.pixel_shift_y) if (config.pixel_shift_x and config.pixel_shift_y) else None

        boxes, original_res = get_processed_image_boxes(
            image_path,
            tiles,
            color_depth=config.color_depth,
            image_scale=config.image_scale,
            pixel_shift=pixel_shift,
            pool_size=config.pool_size
        )

        job_status[job_id] = {"status": "running", "progress": 70, "message": "Creating tiled image..."}

        img = create_tiled_image(boxes, original_res, overlap_tiles=config.overlap_tiles)

        output_path = OUTPUT_DIR / f"{job_id}.png"
        cv2.imwrite(str(output_path), img)

        job_status[job_id] = {"status": "completed", "progress": 100, "message": "Done!", "output_path": str(output_path)}
    except Exception as e:
        job_status[job_id] = {"status": "failed", "progress": 0, "message": str(e)}


def run_gen_tiles_job(job_id: str, image_path: str, config: GenTilesConfig):
    try:
        job_status[job_id] = {"status": "running", "progress": 0, "message": "Generating tiles..."}

        img_dir = os.path.dirname(image_path)
        img_name, ext = os.path.basename(image_path).rsplit('.', 1)
        out_folder = TILES_DIR / f"gen_{job_id}"
        out_folder.mkdir(parents=True, exist_ok=True)

        img = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
        img = img.astype('float')

        height, width, channels = img.shape
        center = (width / 2, height / 2)

        total_colors = (config.depth + 1) ** 3
        total_rotations = len(config.rotations)
        total = total_colors * total_rotations
        current = 0

        for b in np.arange(0, 1.01, 1 / config.depth):
            for g in np.arange(0, 1.01, 1 / config.depth):
                for r in np.arange(0, 1.01, 1 / config.depth):
                    mult_vector = [b, g, r]
                    if channels == 4:
                        mult_vector.append(1)
                    new_img = img * mult_vector
                    new_img = new_img.astype('uint8')
                    for rotation in config.rotations:
                        rotation_matrix = cv2.getRotationMatrix2D(center, rotation, 1)
                        abs_cos = abs(rotation_matrix[0, 0])
                        abs_sin = abs(rotation_matrix[0, 1])
                        new_w = int(height * abs_sin + width * abs_cos)
                        new_h = int(height * abs_cos + width * abs_sin)
                        rotation_matrix[0, 2] += new_w / 2 - center[0]
                        rotation_matrix[1, 2] += new_h / 2 - center[1]
                        cv2.imwrite(
                            f'{out_folder}/{img_name}_{round(r, 1)}_{round(g, 1)}_{round(b, 1)}_r{rotation}.{ext}',
                            cv2.warpAffine(new_img, rotation_matrix, (new_w, new_h)),
                            [cv2.IMWRITE_PNG_COMPRESSION, 9])
                        current += 1
                        job_status[job_id] = {
                            "status": "running",
                            "progress": int(current / total * 100),
                            "message": f"Generating tiles... {current}/{total}"
                        }

        job_status[job_id] = {
            "status": "completed",
            "progress": 100,
            "message": "Tiles generated successfully!",
            "tiles_folder": str(out_folder)
        }
    except Exception as e:
        job_status[job_id] = {"status": "failed", "progress": 0, "message": str(e)}


@app.get("/", response_class=HTMLResponse)
async def root():
    html_path = Path(__file__).parent / "static" / "index.html"
    if html_path.exists():
        return FileResponse(str(html_path))
    return HTMLResponse(content="<h1>Tiler Web API</h1><p>Visit <a href='/docs'>/docs</a> for API documentation.</p>")


@app.post("/api/upload/image")
async def upload_image(file: UploadFile = File(...)):
    job_id = str(uuid.uuid4())
    ext = Path(file.filename).suffix or ".png"
    file_path = UPLOAD_DIR / f"{job_id}{ext}"

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    return {"job_id": job_id, "filename": file.filename, "path": str(file_path)}


@app.post("/api/upload/tiles")
async def upload_tiles(files: List[UploadFile] = File(...)):
    job_id = str(uuid.uuid4())
    tiles_folder = TILES_DIR / job_id
    tiles_folder.mkdir(parents=True, exist_ok=True)

    uploaded_files = []
    for file in files:
        file_path = tiles_folder / file.filename
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        uploaded_files.append(file.filename)

    return {"job_id": job_id, "tiles_folder": str(tiles_folder), "uploaded_files": uploaded_files}


@app.post("/api/gen-tiles")
async def generate_tiles(
    background_tasks: BackgroundTasks,
    image_job_id: str = Form(...),
    depth: int = Form(4),
    rotations: str = Form("[0]")
):
    image_files = list(UPLOAD_DIR.glob(f"{image_job_id}.*"))
    if not image_files:
        raise HTTPException(status_code=404, detail="Image not found")

    image_path = str(image_files[0])
    job_id = str(uuid.uuid4())

    try:
        rotations_list = eval(rotations)
        if not isinstance(rotations_list, list):
            rotations_list = [0]
    except:
        rotations_list = [0]

    config = GenTilesConfig(depth=depth, rotations=rotations_list)

    background_tasks.add_task(run_gen_tiles_job, job_id, image_path, config)

    return {"job_id": job_id, "status": "started"}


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
    image_files = list(UPLOAD_DIR.glob(f"{image_job_id}.*"))
    if not image_files:
        raise HTTPException(status_code=404, detail="Image not found")

    tiles_folders = [TILES_DIR / tiles_job_id]
    gen_folder = TILES_DIR / f"gen_{tiles_job_id}"
    if gen_folder.exists():
        tiles_folders = [gen_folder]

    if not any(f.exists() for f in tiles_folders):
        raise HTTPException(status_code=404, detail="Tiles folder not found")

    image_path = str(image_files[0])
    tiles_paths = [str(f) for f in tiles_folders if f.exists()]
    job_id = str(uuid.uuid4())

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

    background_tasks.add_task(run_tiler_job, job_id, image_path, tiles_paths, config)

    return {"job_id": job_id, "status": "started"}


@app.get("/api/status/{job_id}")
async def get_job_status(job_id: str):
    if job_id not in job_status:
        raise HTTPException(status_code=404, detail="Job not found")
    return job_status[job_id]


@app.get("/api/output/{job_id}")
async def get_output(job_id: str):
    output_path = OUTPUT_DIR / f"{job_id}.png"
    if not output_path.exists():
        raise HTTPException(status_code=404, detail="Output not found")
    return FileResponse(str(output_path), media_type="image/png")


@app.get("/api/tiles/list")
async def list_available_tiles():
    tiles_info = []
    
    original_tiles_dir = Path(__file__).parent.parent / "tiles"
    if original_tiles_dir.exists():
        for item in original_tiles_dir.iterdir():
            if item.is_dir():
                tile_count = len(list(item.glob("*.png"))) + len(list(item.glob("*.jpg")))
                tiles_info.append({
                    "name": item.name,
                    "path": str(item),
                    "type": "builtin",
                    "tile_count": tile_count
                })
    
    for item in TILES_DIR.iterdir():
        if item.is_dir():
            tile_count = len(list(item.glob("*.png"))) + len(list(item.glob("*.jpg")))
            tiles_info.append({
                "name": item.name,
                "path": str(item),
                "type": "uploaded" if not item.name.startswith("gen_") else "generated",
                "tile_count": tile_count
            })
    
    return {"tiles": tiles_info}


static_dir = Path(__file__).parent / "static"
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

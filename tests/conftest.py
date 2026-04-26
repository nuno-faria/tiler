import os
import sys
import tempfile
import shutil
import numpy as np
import cv2
from pathlib import Path
from typing import Tuple, Dict, Any, Generator
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "web"))


@pytest.fixture
def temp_dir() -> Generator[str, None, None]:
    temp_path = tempfile.mkdtemp(prefix="tiler_test_")
    yield temp_path
    if os.path.exists(temp_path):
        shutil.rmtree(temp_path)


@pytest.fixture
def test_image_3ch() -> np.ndarray:
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    cv2.rectangle(img, (10, 10), (40, 40), (255, 0, 0), -1)
    cv2.rectangle(img, (60, 60), (90, 90), (0, 255, 0), -1)
    return img


@pytest.fixture
def test_image_4ch() -> np.ndarray:
    img = np.zeros((100, 100, 4), dtype=np.uint8)
    img[:, :, 3] = 255
    cv2.rectangle(img, (10, 10), (40, 40), (255, 0, 0, 255), -1)
    cv2.rectangle(img, (60, 60), (90, 90), (0, 255, 0, 255), -1)
    return img


@pytest.fixture
def test_image_path(temp_dir: str, test_image_3ch: np.ndarray) -> str:
    img_path = os.path.join(temp_dir, "test_image.png")
    cv2.imwrite(img_path, test_image_3ch)
    return img_path


@pytest.fixture
def test_image_4ch_path(temp_dir: str, test_image_4ch: np.ndarray) -> str:
    img_path = os.path.join(temp_dir, "test_image_4ch.png")
    cv2.imwrite(img_path, test_image_4ch)
    return img_path


@pytest.fixture
def test_tiles_dir(temp_dir: str) -> str:
    tiles_path = os.path.join(temp_dir, "tiles")
    os.makedirs(tiles_path, exist_ok=True)
    
    colors = [
        (255, 0, 0),
        (0, 255, 0),
        (0, 0, 255),
        (255, 255, 0),
        (255, 0, 255),
        (0, 255, 255),
    ]
    
    for i, color in enumerate(colors):
        tile = np.zeros((50, 50, 4), dtype=np.uint8)
        tile[:, :, :3] = color
        tile[:, :, 3] = 255
        cv2.imwrite(os.path.join(tiles_path, f"tile_{i}.png"), tile)
    
    return tiles_path


@pytest.fixture
def large_test_image(temp_dir: str) -> str:
    img = np.zeros((2000, 2000, 3), dtype=np.uint8)
    cv2.rectangle(img, (100, 100), (500, 500), (255, 0, 0), -1)
    cv2.rectangle(img, (1000, 1000), (1500, 1500), (0, 255, 0), -1)
    img_path = os.path.join(temp_dir, "large_image.png")
    cv2.imwrite(img_path, img)
    return img_path


@pytest.fixture
def empty_file(temp_dir: str) -> str:
    empty_path = os.path.join(temp_dir, "empty.txt")
    with open(empty_path, "w") as f:
        pass
    return empty_path


@pytest.fixture
def invalid_image_file(temp_dir: str) -> str:
    invalid_path = os.path.join(temp_dir, "fake.png")
    with open(invalid_path, "wb") as f:
        f.write(b"not a valid image data")
    return invalid_path


@pytest.fixture
def test_config() -> Dict[str, Any]:
    return {
        "color_depth": 32,
        "image_scale": 1.0,
        "resizing_scales": [0.5, 0.4, 0.3, 0.2, 0.1],
        "pixel_shift_x": 5,
        "pixel_shift_y": 5,
        "overlap_tiles": False,
        "pool_size": 4,
    }


@pytest.fixture
def caplog_custom(caplog):
    import logging
    caplog.set_level(logging.INFO)
    return caplog


@pytest.fixture(scope="function")
def mock_conf_module():
    import conf
    original_color_depth = getattr(conf, 'COLOR_DEPTH', 32)
    original_image_scale = getattr(conf, 'IMAGE_SCALE', 1.0)
    original_resizing_scales = getattr(conf, 'RESIZING_SCALES', [0.5, 0.4, 0.3, 0.2, 0.1])
    original_pixel_shift = getattr(conf, 'PIXEL_SHIFT', (5, 5))
    original_pool_size = getattr(conf, 'POOL_SIZE', 8)
    original_overlap_tiles = getattr(conf, 'OVERLAP_TILES', False)
    
    conf.COLOR_DEPTH = 32
    conf.IMAGE_SCALE = 1.0
    conf.RESIZING_SCALES = [0.5, 0.4, 0.3, 0.2, 0.1]
    conf.PIXEL_SHIFT = (5, 5)
    conf.POOL_SIZE = 2
    conf.OVERLAP_TILES = False
    
    yield conf
    
    conf.COLOR_DEPTH = original_color_depth
    conf.IMAGE_SCALE = original_image_scale
    conf.RESIZING_SCALES = original_resizing_scales
    conf.PIXEL_SHIFT = original_pixel_shift
    conf.POOL_SIZE = original_pool_size
    conf.OVERLAP_TILES = original_overlap_tiles


@pytest.fixture
def test_web_app():
    try:
        import web.main as web_main
        return web_main.app
    except ImportError:
        pytest.skip("Web module not available")

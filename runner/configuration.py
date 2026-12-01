"""Read/write the shared JSON settings and resolve paths relative to Projet."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT/'config.json'


def project_path(name):
    path = Path(name)
    return path if path.is_absolute() else ROOT/path


def load_config(path=None):
    path = DEFAULT_CONFIG if path is None else Path(path)
    if not path.is_absolute() and not path.is_file():
        path = project_path(path)
    with path.open(encoding='utf-8') as file:
        config = json.load(file)
    config['marker_sizes_mm'] = {int(key):value for key,value in config['marker_sizes_mm'].items()}
    # Notebook and live runner use the same last measured cardboard colour.
    settings = config['segmentation']
    sample_path = project_path(settings['sample_file'])
    if sample_path.is_file():
        sample = json.loads(sample_path.read_text(encoding='utf-8'))
        settings['cardboard_bgr'] = sample['bgr']
        if 'saturation_tolerance' in sample:
            settings['saturation_tolerance'] = sample['saturation_tolerance']
    validate_config(config)
    return config


def save_config(config,path=None):
    path = DEFAULT_CONFIG if path is None else project_path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(config,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    return path


def camera_settings(config,profile=None,recorded=False):
    camera = config['camera']
    name = profile or camera['recorded_profile' if recorded else 'active']
    if name not in camera['profiles']:
        raise ValueError(f'Unknown camera profile {name!r}; choose {list(camera["profiles"])}')
    return camera['profiles'][name]


def validate_config(config,live=False):
    camera_settings(config)
    camera_settings(config,recorded=True)
    required = ('bottom_left','bottom_right','top_right','top_left','traveler','ferry','pizzeria')
    ids = []
    for role in required:
        item = config['markers'][role]
        ids.append(item['id'])
        size = item.get('size_mm',config['marker_sizes_mm'].get(item['id']))
        if size is None or size<=0:
            raise ValueError(f'Missing positive marker size for {role}, ID {item["id"]}')
    if len(set(ids))!=len(ids):
        raise ValueError('Each marker role needs a unique ID')
    for name,item in config['camera']['profiles'].items():
        if len(item['size'])!=2 or min(item['size'])<=0 or item['id']<0:
            raise ValueError(f'Invalid capture settings for camera {name}')
        if not project_path(item['calibration']).is_file():
            raise FileNotFoundError(project_path(item['calibration']))
    if live:
        from .robots import robot_assignments
        for role,robot in robot_assignments(config).items():
            if not project_path(robot['calibration']).is_file():
                raise FileNotFoundError(f'{role} ({robot["name"]}): missing motor calibration: '
                                        f'{project_path(robot["calibration"])}')
    return True

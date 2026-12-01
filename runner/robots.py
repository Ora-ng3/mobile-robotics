"""Friendly Thymio names, stable node UUIDs and motor calibration files.

Role geometry stays in config.json; physical robot identities stay in thymios.json.
TDM's display name and group ID are never used to select a robot.
"""
import json
from uuid import UUID

from .configuration import project_path

DEFAULT_REGISTRY = 'thymios.json'


def load_thymios(path=DEFAULT_REGISTRY):
    return json.loads(project_path(path).read_text(encoding='utf-8'))


def add_thymio(name, node_id, *, group_id=None, calibration=None, path=DEFAULT_REGISTRY):
    """Add/update a friendly name, then save the registry. No robot connection needed."""
    if not isinstance(name, str) or not name.strip() or any(c in name for c in '<>:"/\\|?*'):
        raise ValueError('Use a nonempty robot name suitable for a file name')
    name = name.strip()
    node_id = str(UUID(node_id))
    file = project_path(path)
    registry = load_thymios(path) if file.exists() else {}
    for other, item in registry.items():
        if other != name and str(UUID(item['id'])) == node_id:
            raise ValueError(f'This node UUID is already registered as {other!r}')
    item = {'id': node_id}
    if group_id is not None:
        item['group_id'] = str(UUID(group_id))
    if calibration is not None:
        item['calibration'] = str(calibration)
    registry[name] = item
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps(registry, indent=2)+'\n', encoding='utf-8')
    return item


def robot_assignments(config):
    """Resolve each role by friendly name; changing a role also changes its calibration."""
    registry = load_thymios(config.get('thymio_registry', DEFAULT_REGISTRY))
    assignments = {}
    for role, settings in config['robots'].items():
        name = settings.get('name')
        if name not in registry:
            raise ValueError(f'{role}: unknown Thymio name {name!r}; choose {list(registry)}')
        item = registry[name]
        assignments[role] = dict(name=name, tdm_id=str(UUID(item['id'])),
                                 calibration=item.get('calibration', f'calibrations/{name}_motor_calibration.npz'))
    ids = [item['tdm_id'] for item in assignments.values()]
    if len(set(ids)) != len(ids):
        raise ValueError('The two robot roles must use different Thymio node UUIDs')
    return assignments
